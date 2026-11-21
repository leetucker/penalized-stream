"""How close is the one-pass cross-validation with several fixed effects
(cv_fixed_effects="full_sample") to the exact one ("refit")?

    python benchmarks/fe_cv_study.py                 # the full grid, 10 replications
    python benchmarks/fe_cv_study.py --reps 2        # quicker
    python benchmarks/fe_cv_study.py --summarize     # the tables from the CSV

The two share the penalty path (it is fitted to all the rows either way); only
the cross-validated error that chooses along it differs. So each replication
fits both and records, for lambda_min and lambda_1se, whether the chosen
penalty and the selected covariates differ, how far apart the two
cross-validation curves are, and the prediction error each choice implies,
(b - beta)' S (b - beta), with S the covariates' covariance after the fixed
effects are partialled out (the excess risk of the covariates' part of the
prediction).

The model: y = x'beta + worker + firm (+ year) + noise; 30 covariates, 5 of them
nonzero; 40,000 rows. The grid:

* fixed effects: worker + firm, or worker + firm + year;
* worker groups: 200 of about 200 rows, or 8,000 of about 5;
* firms: 100 of about 400 rows, or 2,000 of about 20 (the firm and year
  effects are the only way a held-out row's outcome reaches its own
  residual, since the folds are whole worker groups);
* balance: workers and firms drawn uniformly, or with power-law sizes;
* correlation: covariates independent of the fixed effects (but for a small
  share), or with a large worker and firm component.

The folds are the default: groups of the worker effect (the one with the most
levels). Results go to benchmarks/results/fe_cv_study.csv.
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
CSV = HERE / "results" / "fe_cv_study.csv"
N, K, S = 40_000, 30, 5
N_YEARS = 8
GRID = {
    "fixed_effects": ["worker + firm", "worker + firm + year"],
    "groups": ["few large", "many small"],
    "firms": [100, 2000],
    "balance": ["balanced", "unbalanced"],
    "correlation": ["weak", "strong"],
}


def simulate(sc, seed):
    rng = np.random.default_rng(seed)
    G = 200 if sc["groups"] == "few large" else 8_000

    def draw(levels):
        if sc["balance"] == "balanced":
            return rng.integers(0, levels, N)
        p = 1.0 / np.arange(1, levels + 1) ** 0.9
        return rng.choice(levels, N, p=p / p.sum())

    n_firms = int(sc["firms"])
    worker, firm = draw(G), draw(n_firms)
    year = rng.integers(0, N_YEARS, N)
    c = 0.2 if sc["correlation"] == "weak" else 1.5
    a = rng.standard_normal((G, K))
    b = rng.standard_normal((n_firms, K))
    X = rng.standard_normal((N, K)) + c * (a[worker] + b[firm])
    beta = np.zeros(K)
    beta[np.linspace(0, K - 1, S).astype(int)] = [1.0, -0.7, 0.5, -0.35, 0.2]
    alpha = rng.standard_normal(G) * 1.0
    psi = rng.standard_normal(n_firms) * 0.7
    tau = rng.standard_normal(N_YEARS) * 0.5
    y = X @ beta + alpha[worker] + psi[firm] + 2.0 * rng.standard_normal(N)
    if "year" in sc["fixed_effects"]:
        y = y + tau[year]
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(K)}
                      | {"y": y, "worker": worker, "firm": firm, "year": year})
    return df, beta


def excess_risk(fit, which, beta, Sigma):
    d = np.array([fit.coef(which)[n] for n in fit.coefnames]) - beta
    return float(d @ Sigma @ d)


def within_cov(fit):
    """The covariates' covariance after the fixed effects (from the fit's
    full-sample cross-products)."""
    cp = fit._cp
    G = cp.total()[1:, 1:]
    W = cp.weight_sums.sum()
    mu = cp.sums.sum(axis=0)[1:] / W
    return G / W - np.outer(mu, mu)


def one(sc, rep, workdir):
    from penalized_stream import lasso_stream
    df, beta = simulate(sc, 10_000 * rep + zlib.crc32(json.dumps(sc, sort_keys=True).encode()) % 9973)
    rhs = " + ".join(f"x{j}" for j in range(K))
    fml = f"y ~ {rhs} | {sc['fixed_effects']}"
    t = time.perf_counter()
    approx = lasso_stream(fml, df, workdir=workdir, verbose=False)
    t_approx = time.perf_counter() - t
    t = time.perf_counter()
    exact = lasso_stream(fml, df, cv_fixed_effects="refit", workdir=workdir, verbose=False)
    t_exact = time.perf_counter() - t
    assert np.allclose(approx.coef_path, exact.coef_path)
    Sigma = within_cov(approx)
    rel_gap = np.abs(approx.cv_mean - exact.cv_mean) / exact.cv_mean
    row = {**sc, "rep": rep, "n_obs": approx.n_obs,
           "seconds_approx": round(t_approx, 2), "seconds_exact": round(t_exact, 2),
           "cv_gap_max": float(rel_gap.max()),
           "cv_gap_at_exact_min": float(rel_gap[exact._index("lambda_min")]),
           "cv_level_bias": float(np.mean((approx.cv_mean - exact.cv_mean) / exact.cv_mean))}
    for which in ("lambda_min", "lambda_1se"):
        ia, ie = approx._index(which), exact._index(which)
        sa, se = set(approx.selected(which)), set(exact.selected(which))
        ra, re_ = (excess_risk(approx, which, beta, Sigma),
                   excess_risk(exact, which, beta, Sigma))
        row.update({f"{which}_steps": ia - ie,
                    f"{which}_same": ia == ie,
                    f"{which}_selected_diff": len(sa ^ se),
                    f"{which}_n_selected_approx": len(sa),
                    f"{which}_n_selected_exact": len(se),
                    f"{which}_risk_approx": ra, f"{which}_risk_exact": re_,
                    f"{which}_risk_ratio": ra / re_ if re_ > 0 else 1.0})
    return row


def summarize():
    d = pl.read_csv(CSV)
    by = list(GRID)
    agg = d.group_by(by, maintain_order=True).agg(
        pl.len().alias("reps"),
        (pl.col("cv_gap_max").median() * 100).round(2).alias("cv gap % (median of max)"),
        (pl.col("cv_level_bias").mean() * 100).round(2).alias("cv bias % (mean)"),
        (pl.col("lambda_min_same").mean() * 100).round(0).alias("same lambda_min %"),
        pl.col("lambda_min_steps").abs().max().alias("max steps (min)"),
        pl.col("lambda_min_selected_diff").mean().round(2).alias("sel. diff (min)"),
        ((pl.col("lambda_min_risk_ratio").mean() - 1) * 100).round(2).alias("risk % (min)"),
        (pl.col("lambda_1se_same").mean() * 100).round(0).alias("same lambda_1se %"),
        pl.col("lambda_1se_selected_diff").mean().round(2).alias("sel. diff (1se)"),
        ((pl.col("lambda_1se_risk_ratio").mean() - 1) * 100).round(2).alias("risk % (1se)"),
        (pl.col("seconds_exact") / pl.col("seconds_approx")).median().round(1)
        .alias("time ratio"),
    ).sort(by)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=300, fmt_str_lengths=30,
                   tbl_hide_dataframe_shape=True):
        print(agg)
        overall = d.select(
            (pl.col("lambda_min_same").mean() * 100).round(1).alias("same lambda_min %"),
            (pl.col("lambda_1se_same").mean() * 100).round(1).alias("same lambda_1se %"),
            ((pl.col("lambda_min_risk_ratio").mean() - 1) * 100).round(2).alias("risk % (min)"),
            ((pl.col("lambda_1se_risk_ratio").mean() - 1) * 100).round(2).alias("risk % (1se)"),
            ((pl.col("lambda_min_risk_ratio").max() - 1) * 100).round(1)
            .alias("worst risk % (min)"),
        )
        print(overall)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize()
        return
    warnings.simplefilter("ignore")
    CSV.parent.mkdir(parents=True, exist_ok=True)
    done = pl.read_csv(CSV).to_dicts() if CSV.exists() else []
    seen = {(*(r[k] for k in GRID), r["rep"]) for r in done}
    rows = list(done)
    with tempfile.TemporaryDirectory(prefix="fe_cv_") as workdir:
        for values in itertools.product(*GRID.values()):
            sc = dict(zip(GRID, values, strict=True))
            for rep in range(args.reps):
                if (*values, rep) in seen:
                    continue
                row = one(sc, rep, workdir)
                rows.append(row)
                pl.DataFrame(rows).write_csv(CSV)
                print(json.dumps({k: row[k] for k in [*GRID, "rep", "cv_gap_max",
                                                     "lambda_min_same",
                                                     "lambda_min_risk_ratio",
                                                     "seconds_exact"]}), flush=True)
    summarize()


if __name__ == "__main__":
    main()
