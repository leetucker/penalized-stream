"""Exact cross-validation with several fixed effects (cv_fixed_effects="refit").

For each fold, the fixed effects are estimated again on the other folds'
rows alone, so no held-out outcome helps residualize the held-out rows:

* the training cross-products are those of the training rows, residualized
  by their own fixed effects (`cross_products` on them);
* the held-out rows are residualized with the training rows' estimates of
  the fixed effects (`HDFEResult.solve_normal_equations` gives every
  variable's projection on them at once). When the folds are the groups of
  a fixed effect, a held-out group has no training estimate of its own
  effect: its rows are demeaned within the group instead (after the other
  effects are taken out), as with one fixed effect. Held-out rows at a level
  the training rows do not have are left out of the held-out error and
  counted (``diagnostics["refit_unmatched_rows"]``).

About `n_folds` times the work of the one-pass version: each fold is a fit
of its own.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from hdfe_stream import StreamingHDFE
from hdfe_stream.core.crossprod import cross_products
from hdfe_stream.core.utils import as_lazy

from ._design import PASSTHROUGH, _fe_columns
from ._fit import path_function, penalty_factors
from ._folds import FOLD, with_folds
from ._solver import moments, sse

_W = "__ps_w"


def _heldout_matrix(path):
    """[[W, s'], [s, G]] of the held-out residual rows in a Parquet file."""
    M = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=262_144):
        cols = [batch.column(j).to_numpy(zero_copy_only=False)
                for j in range(batch.num_columns)]
        w = cols[0]
        V = np.column_stack([np.ones(len(w)), *cols[1:]])
        part = (V * w[:, None]).T @ V
        M = part if M is None else M + part
    return M


def refit_cv(design, path, *, l1_ratio, standardize, tol, options, groups=None):
    """Fill `path`'s cross-validation by refitting the fixed effects per fold."""
    opts = {k: v for k, v in (options or {}).items() if k in PASSTHROUGH and k != "stream"}
    opts.setdefault("verbose", False)
    K, fe = design.n_folds, design.fe
    names = [design.depvar, *design.names]
    variables = [(nm, design.exprs[nm]) for nm in names]
    folds_on = None if design.fold_by == "rows" else _fe_columns(design.fold_by)
    lf = with_folds(as_lazy(design.source), K, design.seed, folds_on)
    pf = penalty_factors(design.names, design.unpenalized)
    w_expr = (pl.lit(1.0) if design.weights is None else
              (pl.col(design.weights) if isinstance(design.weights, str)
               else design.weights)).cast(pl.Float64)
    group_fe = design.fold_by if design.fold_by in fe else None
    other_fe = [d for d in fe if d != group_fe]
    rhs = [f"__ps_rhs{j}" for j in range(len(names))]
    tmp = Path(tempfile.mkdtemp(prefix="ps_refit_", dir=opts.get("workdir")))
    sse_f, W_f, unmatched = [], [], 0
    try:
        for f in range(K):
            train = lf.filter(pl.col(FOLD) != f).drop(FOLD)
            held = lf.filter(pl.col(FOLD) == f).drop(FOLD)
            cpf = cross_products(train, variables, fe, weights=design.weights,
                                 weights_type=design.weights_type, **opts)
            m = moments(cpf.total(), cpf.sums.sum(axis=0), cpf.weight_sums.sum(),
                        int(cpf.counts.sum()), standardize)
            beta, icpt, _ = path_function(groups)(m, path.lambdas, l1_ratio, pf, tol)
            # the training rows' fixed effects, for every variable at once
            est = StreamingHDFE(y=[variables[0]], x=None, fe=fe, weights=design.weights,
                                weights_type=design.weights_type, keep_intermediates=True,
                                save_resid=False, **opts)
            res = est.fit(train)
            used = res.sample(check=False).filter(pl.col("in_sample")).drop(
                ["in_sample", "dropped_because", res._sample["row_id"]], strict=False)
            used = used.with_columns([(w_expr * e).alias(r) for (_, e), r in
                                      zip(variables, rhs, strict=True)])
            sol = res.solve_normal_equations(used, rhs)
            frame = held.with_columns([e.alias(f"__ps_v{j}") for j, (_, e) in
                                       enumerate(variables)] + [w_expr.alias(_W)])
            parts = {j: [] for j in range(len(names))}
            for i, d in enumerate(other_fe):
                keys = _fe_columns(d)
                table = sol.fixef(d)
                tschema = table.collect_schema()
                tk = [f"__ps_k{i}_{c}" for c in range(len(keys))]
                vals = [f"__ps_fe{i}_{j}" for j in range(len(names))]
                table = table.select(*[pl.col(k).alias(t) for k, t in zip(keys, tk, strict=True)],
                                     *[pl.col(r).alias(v) for r, v in zip(rhs, vals, strict=True)])
                frame = frame.with_columns(pl.col(k).cast(tschema[k], strict=False).alias(t)
                                           for k, t in zip(keys, tk, strict=True))
                frame = frame.join(table, on=tk, how="left")
                for j in range(len(names)):
                    parts[j].append(pl.col(vals[j]))
            resid = []
            for j in range(len(names)):
                r = pl.col(f"__ps_v{j}") - (pl.sum_horizontal(parts[j]) if parts[j]
                                            else pl.lit(0.0))
                resid.append(r.alias(f"__ps_r{j}"))
            frame = frame.with_columns(resid)
            complete = pl.all_horizontal([pl.col(c).is_not_null()
                                          for js in parts.values() for c in
                                          [p.meta.output_name() for p in js]]
                                         + [pl.col(f"__ps_v{j}").is_finite()
                                            for j in range(len(names))]
                                         + [pl.col(_W).is_finite()])
            n_held = held.select(pl.len()).collect(engine="streaming").item()
            frame = frame.filter(complete)
            if group_fe is not None:
                g = _fe_columns(group_fe)
                frame = frame.with_columns([
                    (pl.col(f"__ps_r{j}") - (pl.col(_W) * pl.col(f"__ps_r{j}")).sum().over(g)
                     / pl.col(_W).sum().over(g)).alias(f"__ps_r{j}")
                    for j in range(len(names))])
            out = tmp / f"fold{f}.parquet"
            frame.select(_W, *[f"__ps_r{j}" for j in range(len(names))]).sink_parquet(out)
            M = _heldout_matrix(out)
            n_used = 0 if M is None else int(round(pq.ParquetFile(out).metadata.num_rows))
            unmatched += n_held - n_used
            if M is None:
                sse_f.append(np.zeros(len(path.lambdas)))
                W_f.append(0.0)
            else:
                sse_f.append(sse(M, beta, icpt))
                W_f.append(float(M[0, 0]))
            sol.cleanup()
            del res, est, sol
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sse_f, W_f = np.array(sse_f), np.array(W_f)
    keep = W_f > 0
    path.cv_folds = sse_f[keep] / W_f[keep, None]
    path.cv_mean = sse_f[keep].sum(axis=0) / W_f[keep].sum()
    share = W_f[keep] / W_f[keep].sum()
    Kk = int(keep.sum())
    path.cv_se = np.sqrt((share[:, None] * (path.cv_folds - path.cv_mean) ** 2).sum(axis=0)
                         / max(Kk - 1, 1))
    path.timings["refit_unmatched_rows"] = int(unmatched)
    return path
