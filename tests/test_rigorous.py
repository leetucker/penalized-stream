"""The plug-in penalty against hdm's rlasso."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import lasso_stream

from .conftest import demean


def _hetero(n=1500, k=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 3, k)
    beta = np.zeros(k)
    beta[[0, 2, 5, 11, 17]] = [1.2, -0.9, 0.7, 0.5, -0.4]
    sd = 0.5 + np.abs(X[:, 1] - X[:, 1].mean()) * 0.5
    y = 1.0 + X @ beta + sd * rng.standard_normal(n)
    g = rng.integers(0, 60, n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)} | {"y": y + 0.05 * g, "g": g})
    return df, " + ".join(f"x{j}" for j in range(k))


def _rlasso(run_r, workdir, X, y):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(hdm))
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
fit <- rlasso(X, y)
write.csv(data.frame(beta = fit$beta, index = as.integer(fit$index)), "rl.csv",
          row.names = FALSE)
cat(fit$iter, file = "iter.txt")
""", workdir)
    out = np.genfromtxt(workdir / "rl.csv", delimiter=",", names=True)
    return out["beta"], out["index"].astype(bool), int(open(workdir / "iter.txt").read())


def _post_ols(X, y, sel):
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    b = np.zeros(X.shape[1])
    if sel.any():
        b[sel] = np.linalg.lstsq(Xc[:, sel], yc, rcond=None)[0]
    return b


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rigorous_matches_hdm_rlasso(run_r, workdir, seed):
    df, rhs = _hetero(seed=seed)
    fit = lasso_stream(f"y ~ {rhs}", df, penalty="rigorous", workdir=workdir,
                       verbose=False)
    X = df.select(fit.coefnames).to_numpy()
    y = df["y"].to_numpy()
    beta_hdm, index_hdm, iter_hdm = _rlasso(run_r, workdir, X, y)
    ours = np.array([b != 0 for b in fit.coef_path[fit.index]])
    assert (ours == index_hdm).all(), (np.flatnonzero(ours), np.flatnonzero(index_hdm))
    np.testing.assert_allclose(_post_ols(X, y, ours), beta_hdm, rtol=1e-8, atol=1e-10)
    # hdm counts one past the last lasso it ran
    assert fit.diagnostics["rigorous"]["iterations"] == iter_hdm - 1
    assert fit.penalty_rule == "rigorous"


def test_rigorous_with_a_fixed_effect_is_rlasso_on_demeaned_data(run_r, workdir):
    df, rhs = _hetero(seed=4)
    fit = lasso_stream(f"y ~ {rhs} | g", df, penalty="rigorous", fixef_rm="none",
                       workdir=workdir, verbose=False)
    R = demean(df, ["y", *fit.coefnames], ["g"])
    _, index_hdm, _ = _rlasso(run_r, workdir, R[:, 1:], R[:, 0])
    ours = fit.coef_path[fit.index] != 0
    assert (ours == index_hdm).all()


def test_cluster_loadings_are_larger_with_correlated_clusters(workdir):
    """Clustered loadings with a cluster-level component in the errors:
    larger than the heteroskedastic ones, so fewer covariates are selected."""
    rng = np.random.default_rng(7)
    n, k = 3000, 30
    cl = rng.integers(0, 60, n)
    X = rng.standard_normal((n, k)) + rng.standard_normal((60, k))[cl]
    y = X[:, 0] - 0.5 * X[:, 1] + 2.0 * rng.standard_normal(60)[cl] + rng.standard_normal(n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)} | {"y": y, "cl": cl})
    rhs = " + ".join(f"x{j}" for j in range(k))
    het = lasso_stream(f"y ~ {rhs}", df, penalty="rigorous", workdir=workdir, verbose=False)
    clu = lasso_stream(f"y ~ {rhs}", df, penalty="rigorous", cluster="cl", workdir=workdir,
                       verbose=False)
    assert (clu.loadings[:2] > het.loadings[:2]).all()
    assert set(clu.selected()) <= set(het.selected()) and "x0" in clu.selected()
