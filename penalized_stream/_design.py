"""From a formula and data to the folds' cross-products.

The formula is pyfixest's (``"y ~ x1 + i(region) | worker + firm"``), compiled
by hdfe_stream's own compiler, so coefficient names and coding are the same.
The fixed effects are partialled out of every variable by
`hdfe_stream.core.crossprod.cross_products`, which also keeps each fold's
cross-products apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from hdfe_stream.core.crossprod import CrossProducts, cross_products
from hdfe_stream.core.feterms import parse_fe
from hdfe_stream.core.formula import categorical_vars, compile_design, parse_formula
from hdfe_stream.core.utils import as_lazy

from ._folds import FOLD, with_folds

# the estimator options that pass straight through to hdfe_stream
PASSTHROUGH = ("workdir", "n_threads", "max_memory_gb", "memory_reserve", "fixef_rm",
               "connected", "connected_fe", "min_degree", "stream", "solver", "tol",
               "maxiter", "batch_rows", "row_group_size", "verbose", "logger", "log_level",
               "row_id", "device", "polars_engine")


@dataclass
class Design:
    """A compiled model and the cross-products of its variables."""

    formula: str
    depvar: str
    names: list[str]            # covariates, in design order
    unpenalized: list[str]      # the subset of `names` left unpenalized
    fe: list[str]
    fold_by: str | None         # "rows", a column, or None (no folds)
    n_folds: int
    cp: CrossProducts
    shift: np.ndarray           # added back: v = stored + shift (zeros with fixed effects)
    exprs: dict                 # name -> Polars expression (the covariates and y)
    source: Any
    weights: Any
    weights_type: str
    seed: int = 0


def _levels(lf, rhs_parts, schema):
    cats = set()
    for rhs in rhs_parts:
        if rhs:
            cats |= categorical_vars(rhs, schema)
    levels = {}
    for v in sorted(cats):
        u = lf.select(pl.col(v).drop_nulls().unique().sort()).collect(engine="streaming")
        levels[v] = u[v].to_list()
    return levels


def parse_model(fml: str, unpenalized: Any, lf: pl.LazyFrame):
    """Compile `fml` (one model, no IV) and the unpenalized terms."""
    specs = parse_formula(fml)
    if len(specs) != 1:
        raise ValueError(f"{fml!r} describes {len(specs)} models; give one at a time")
    spec = specs[0]
    if spec.iv is not None:
        raise ValueError("instrumental-variable formulas are not supported")
    fe = parse_fe(spec.fe)
    if any("[" in t for t in fe):
        raise ValueError("fixed effects with varying slopes are not supported")
    schema = lf.collect_schema()
    unpen_rhs = unpenalized if isinstance(unpenalized, str) else None
    levels = _levels(lf, [spec.rhs, unpen_rhs], schema)
    (yname, yexpr), cols = compile_design(spec.dep, spec.rhs, schema, levels)
    exprs = {yname: yexpr}
    names = []
    for nm, ex in cols:
        if nm not in exprs:
            exprs[nm] = ex
            names.append(nm)
    unpen = []
    if unpen_rhs is not None:
        _, ucols = compile_design(spec.dep, unpen_rhs, schema, levels)
        for nm, ex in ucols:
            if nm not in exprs:
                exprs[nm] = ex
                names.append(nm)
            unpen.append(nm)
    elif unpenalized:
        unpen = list(unpenalized)
        missing = [u for u in unpen if u not in names]
        if missing:
            raise ValueError(f"unpenalized names {missing} are not covariates of the model; "
                             f"it has {names}")
    if not names:
        raise ValueError(f"{fml!r} has no covariates to penalize")
    if yname in names:
        raise ValueError(f"the outcome {yname!r} is also a covariate")
    return spec, yname, names, list(dict.fromkeys(unpen)), fe, exprs


def _fe_columns(term: str) -> list[str]:
    return [c.strip() for c in term.split("^")]


def _streamed(lf, fe, options):
    """The fixed effect hdfe_stream will stream: `stream=` if given, else
    the one with the most levels (its own rule), decided here so that the
    folds can be made of its groups."""
    if options.get("stream"):
        return options["stream"]
    if len(fe) == 1:
        return fe[0]
    exprs = []
    for i, t in enumerate(fe):
        cols = _fe_columns(t)
        key = pl.col(cols[0]) if len(cols) == 1 else pl.struct(cols).hash(seed=7)
        exprs.append(key.approx_n_unique().alias(f"c{i}"))
    counts = lf.select(exprs).collect(engine="streaming").row(0)
    return fe[int(np.argmax(counts))]


def build(fml: str, data: Any, *, unpenalized=None, weights=None,
          weights_type: str = "aweights", n_folds: int | None = 5, fold_by=None,
          seed: int = 0, save_rows: bool = False, carry=(), options=None) -> Design:
    """Compile the model and make the pass: one Gram matrix per fold."""
    options = dict(options or {})
    lf = as_lazy(data)
    _, yname, names, unpen, fe, exprs = parse_model(fml, unpenalized, lf)
    schema = lf.collect_schema()
    for col in [FOLD]:
        if col in schema:
            raise ValueError(f"the data already has a column named {col!r}")
    # folds
    split_by, folds_on = None, None
    if n_folds is not None:
        if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2, or None")
        if fold_by is None:
            fold_by = _streamed(lf, fe, options) if fe else "rows"
            if fe:
                options["stream"] = fold_by
        if fold_by == "rows":
            folds_on = None
        else:
            folds_on = _fe_columns(fold_by)
            missing = [c for c in folds_on if c not in schema]
            if missing:
                raise ValueError(f"fold_by: columns {missing} not found in the data")
        lf = with_folds(lf, n_folds, seed, folds_on)
        split_by = FOLD
    # without fixed effects, shift by a pilot mean so that centering later
    # does not cancel digits (the shift is exact to add back)
    shift = np.zeros(1 + len(names))
    variables = [(yname, exprs[yname])] + [(nm, exprs[nm]) for nm in names]
    if not fe:
        head = lf.head(10_000).select([e.alias(nm) for nm, e in variables]).collect()
        pilot = np.array([head[nm].drop_nulls().drop_nans().mean() or 0.0
                          for nm, _ in variables], dtype=float)
        pilot = np.where(np.isfinite(pilot), pilot, 0.0)
        # leave a 0/1 indicator alone: centering it later loses at most
        # log10(1 / (1 - p)) digits for a share p, and unshifted it stays
        # sparse, so hdfe-stream forms its products from each row's nonzeros
        def zero_one(col):
            col = col.drop_nulls().drop_nans() if col.dtype.is_float() else col.drop_nulls()
            return bool(((col == 0) | (col == 1)).all())

        indicator = np.array([zero_one(head[nm]) for nm, _ in variables])
        shift = np.where(indicator, 0.0, pilot)
        variables = [(nm, e - float(c)) for (nm, e), c in zip(variables, shift, strict=True)]
    opts = {k: v for k, v in options.items() if k in PASSTHROUGH}
    unknown = sorted(set(options) - set(PASSTHROUGH))
    if unknown:
        raise TypeError(f"unknown options: {unknown}")
    cp = cross_products(lf, variables, fe, weights=weights, weights_type=weights_type,
                        split_by=split_by, n_splits=n_folds if split_by else None,
                        save_rows=save_rows, carry=list(carry), **opts)
    return Design(formula=fml, depvar=yname, names=names, unpenalized=unpen, fe=fe,
                  fold_by=fold_by if n_folds is not None else None,
                  n_folds=n_folds or 1, cp=cp, shift=shift, exprs=exprs, source=data,
                  weights=weights, weights_type=weights_type, seed=seed)
