"""The debiased lasso against hdi's lasso.proj (given our nodewise directions,
initial lasso and sigma), and its behavior."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import debiased_lasso_stream

from .conftest import demean


def _sparse(n=1200, k=25, seed=0, hetero=False):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X = X * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 3, k)
    beta = np.zeros(k)
    beta[[0, 4, 9]] = [1.0, -0.6, 0.4]
    sd = 1.0 + (0.8 * np.abs(X[:, 2] - X[:, 2].mean()) if hetero else 0.0)
    g = rng.integers(0, 50, n)
    y = 0.5 + X @ beta + 0.04 * g + sd * rng.standard_normal(n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)} | {"y": y, "g": g})
    return df, " + ".join(f"x{j}" for j in range(k))


def _hdi(run_r, workdir, X, y, Z, betainit, sigma, robust):
    for name, arr in (("X", X), ("Z", Z)):
        np.savetxt(workdir / f"{name}.csv", arr, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "b.csv", betainit)
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(hdi))
X <- as.matrix(read.csv("X.csv", header = FALSE)); Z <- as.matrix(read.csv("Z.csv", header = FALSE))
y <- scan("y.csv", quiet = TRUE); b <- scan("b.csv", quiet = TRUE)
fit <- suppressWarnings(suppressMessages(lasso.proj(X, y, standardize = FALSE, betainit = b,
    sigma = {sigma!r}, Z = Z, robust = {"TRUE" if robust else "FALSE"},
    suppress.grouptesting = TRUE)))
write.csv(data.frame(bhat = fit$bhat, se = fit$se), "hdi.csv", row.names = FALSE)
""", workdir)
    out = np.genfromtxt(workdir / "hdi.csv", delimiter=",", names=True)
    return out["bhat"], out["se"]


@pytest.mark.parametrize("vcov", ["iid", "hetero"])
def test_matches_hdi_lasso_proj(run_r, workdir, vcov):
    df, rhs = _sparse(seed=1, hetero=vcov == "hetero")
    fit = debiased_lasso_stream(f"y ~ {rhs}", df, vcov=vcov, tol=1e-20, workdir=workdir,
                                verbose=False)
    X = df.select(fit.covariates).to_numpy()
    Z = (X - X.mean(axis=0)) @ fit.nodewise                  # our nodewise residuals
    bhat, se = _hdi(run_r, workdir, X, df["y"].to_numpy(), Z,
                    np.array([fit.lasso[n] for n in fit.covariates]), fit.sigma,
                    vcov == "hetero")
    np.testing.assert_allclose(fit.beta, bhat, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(fit.se, se, rtol=1e-8)


def test_coverage_of_the_true_coefficients(workdir):
    """95% intervals cover the true coefficients at about their nominal rate."""
    hits = []
    for seed in range(12):
        df, rhs = _sparse(n=1500, seed=100 + seed)
        fit = debiased_lasso_stream(f"y ~ {rhs}", df, workdir=workdir, verbose=False)
        truth = np.zeros(25)
        truth[[0, 4, 9]] = [1.0, -0.6, 0.4]
        ci = fit.confint().select(pl.exclude(pl.String)).to_numpy()
        hits += list((ci[:, 0] <= truth) & (truth <= ci[:, 1]))
    assert 0.88 <= np.mean(hits) <= 0.99


def test_fixed_effects_subset_and_clusters(workdir):
    df, rhs = _sparse(seed=3)
    fit = debiased_lasso_stream(f"y ~ {rhs} | g", df, coefficients=["x0", "x4", "x9"],
                                vcov={"CRV1": "g"}, fixef_rm="none", workdir=workdir,
                                verbose=False)
    assert fit.coefnames == ["x0", "x4", "x9"] and fit.vcov_type == "CRV1:g"
    assert fit.n_clusters == {"g": 50} and fit.fe_names == ["g"]
    # the estimate is the same whatever the vcov; on the within data it is the
    # debiased lasso without fixed effects there
    iid = debiased_lasso_stream(f"y ~ {rhs} | g", df, coefficients=["x0", "x4", "x9"],
                                fixef_rm="none", workdir=workdir, verbose=False)
    np.testing.assert_allclose(fit.beta, iid.beta)
    # with given penalties (the folds differ: groups of g, rows without it)
    given = {"penalty": 0.05, "node_penalty": 0.03, "tol": 1e-20}
    fe = debiased_lasso_stream(f"y ~ {rhs} | g", df, coefficients=["x0", "x4", "x9"],
                               fixef_rm="none", workdir=workdir, verbose=False, **given)
    R = demean(df, ["y", *[f"x{j}" for j in range(25)]], ["g"])
    within = pl.DataFrame({"y": R[:, 0], **{f"x{j}": R[:, j + 1] for j in range(25)}})
    plain = debiased_lasso_stream(f"y ~ {rhs}", within, coefficients=["x0", "x4", "x9"],
                                  workdir=workdir, verbose=False, **given)
    iid = fe
    np.testing.assert_allclose(iid.beta, plain.beta, rtol=1e-6, atol=1e-8)
    assert "debiased lasso" in fit.summary_text()
    assert fit.tidy().height == 3


def test_errors(workdir):
    df, rhs = _sparse(seed=4)
    with pytest.raises(ValueError, match="not covariates"):
        debiased_lasso_stream(f"y ~ {rhs}", df, coefficients=["zz"], workdir=workdir,
                              verbose=False)
    with pytest.raises(ValueError, match="one-way"):
        debiased_lasso_stream(f"y ~ {rhs}", df, vcov={"CRV1": "g+x0"}, workdir=workdir,
                              verbose=False)
