"""Agreement with glmnet (lasso paths and cross-validation, with weights,
penalty factors and fixed effects partialled out) and scikit-learn (the
elastic net and ridge)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from penalized_stream import elastic_net_stream, lasso_stream, ridge_stream
from penalized_stream._folds import fold_of

from .conftest import demean, simulate_panel

TIGHT = 1e-22


def _glmnet(run_r, workdir, X, y, lambdas, foldid=None, weights=None, penalty_factor=None):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "lambda.csv", lambdas)
    extra = ""
    if weights is not None:
        np.savetxt(workdir / "w.csv", weights)
        extra += ', weights = scan("w.csv", quiet = TRUE)'
    if penalty_factor is not None:
        np.savetxt(workdir / "pf.csv", penalty_factor)
        extra += ', penalty.factor = scan("pf.csv", quiet = TRUE)'
    cv = ""
    if foldid is not None:
        np.savetxt(workdir / "fold.csv", foldid + 1, fmt="%d")
        cv = f"""
cv <- cv.glmnet(X, y, lambda = lam, foldid = scan("fold.csv", quiet = TRUE){extra},
                control = list(thresh = 1e-18, maxit = 1e7))
write.csv(data.frame(cvm = cv$cvm, cvsd = cv$cvsd), "cv.csv", row.names = FALSE)
"""
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(glmnet))
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
lam <- scan("lambda.csv", quiet = TRUE)
fit <- glmnet(X, y, lambda = lam{extra}, control = list(thresh = 1e-18, maxit = 1e7))
write.csv(as.matrix(t(coef(fit))), "coef.csv", row.names = FALSE)
{cv}""", workdir)
    coef = np.loadtxt(workdir / "coef.csv", delimiter=",", skiprows=1)
    cvd = (np.genfromtxt(workdir / "cv.csv", delimiter=",", names=True)
           if foldid is not None else None)
    return coef, cvd


def _close(a, b, tol, what):
    err = np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(b).max(), 1e-12)
    assert err < tol, f"{what}: relative difference {err:.2e}"


@pytest.mark.parametrize("weighted", [False, True])
def test_lasso_matches_glmnet_without_fixed_effects(run_r, workdir, weighted):
    df, rhs = simulate_panel(seed=1)
    w = "w" if weighted else None
    fit = lasso_stream(f"y ~ {rhs}", df, weights=w, tol=TIGHT, workdir=workdir,
                       verbose=False)
    X = df.select(fit.coefnames).to_numpy()
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    coef, cvd = _glmnet(run_r, workdir, X, df["y"].to_numpy(), fit.lambdas, foldid,
                        df["w"].to_numpy() if weighted else None)
    _close(fit.intercept_path, coef[:, 0], 1e-7, "intercepts")
    _close(fit.coef_path, coef[:, 1:], 1e-7, "coefficients")
    _close(fit.cv_mean, cvd["cvm"], 1e-9, "cv mean")
    _close(fit.cv_se, cvd["cvsd"], 1e-7, "cv se")


def test_unpenalized_matches_glmnet_penalty_factor(run_r, workdir):
    """glmnet rescales penalty factors to sum to the number of covariates,
    so its lambda is ours times (penalized / total)."""
    df, rhs = simulate_panel(seed=2)
    fit = lasso_stream(f"y ~ {rhs}", df, unpenalized=["x1", "x5"], tol=TIGHT,
                       workdir=workdir, verbose=False)
    pf = np.array([0.0 if nm in ("x1", "x5") else 1.0 for nm in fit.coefnames])
    X = df.select(fit.coefnames).to_numpy()
    scale = pf.sum() / len(pf)
    coef, _ = _glmnet(run_r, workdir, X, df["y"].to_numpy(), fit.lambdas * scale,
                      penalty_factor=pf)
    _close(fit.coef_path, coef[:, 1:], 1e-7, "coefficients")
    assert (fit.coef_path[:, [1, 5]] != 0).all(), "unpenalized coefficients are never zero"


@pytest.mark.parametrize("weighted", [False, True])
def test_one_fixed_effect_matches_glmnet_on_demeaned_data(run_r, workdir, weighted):
    """With one fixed effect and folds of its groups, partialling out and
    cross-validation are both exact: glmnet on the demeaned data, same folds."""
    df, rhs = simulate_panel(seed=3)
    w = "w" if weighted else None
    fit = lasso_stream(f"y ~ {rhs} | g", df, weights=w, tol=TIGHT, fixef_rm="none",
                       workdir=workdir, verbose=False)
    assert fit.fold_by == "g"
    R = demean(df, ["y", *fit.coefnames], ["g"], w)
    foldid = fold_of(df["g"].to_numpy().astype(np.uint64), 5, 0)
    coef, cvd = _glmnet(run_r, workdir, R[:, 1:], R[:, 0], fit.lambdas, foldid,
                        df["w"].to_numpy() if weighted else None)
    _close(fit.coef_path, coef[:, 1:], 1e-7, "coefficients")
    _close(fit.cv_mean, cvd["cvm"], 1e-8, "cv mean")
    _close(fit.cv_se, cvd["cvsd"], 1e-6, "cv se")


def test_two_fixed_effects_full_sample_cv_is_glmnet_on_residuals(run_r, workdir):
    """cv_fixed_effects='full_sample': cross-validation of the full-sample
    residuals, which is glmnet's on them with the same folds."""
    df, rhs = simulate_panel(seed=4)
    fit = lasso_stream(f"y ~ {rhs} | g + h", df, tol=TIGHT, fixef_rm="none",
                       workdir=workdir, verbose=False)
    assert fit.fold_by == "g" and fit.cv_fixed_effects == "full_sample"
    R = demean(df, ["y", *fit.coefnames], ["g", "h"])
    foldid = fold_of(df["g"].to_numpy().astype(np.uint64), 5, 0)
    coef, cvd = _glmnet(run_r, workdir, R[:, 1:], R[:, 0], fit.lambdas, foldid)
    _close(fit.coef_path, coef[:, 1:], 1e-6, "coefficients")
    _close(fit.cv_mean, cvd["cvm"], 1e-7, "cv mean")


@pytest.mark.parametrize("l1_ratio", [0.5, 0.2])
def test_elastic_net_matches_scikit_learn(workdir, l1_ratio):
    from sklearn.linear_model import ElasticNet
    df, rhs = simulate_panel(seed=5)
    fit = elastic_net_stream(f"y ~ {rhs}", df, l1_ratio=l1_ratio, n_folds=5, tol=TIGHT,
                             workdir=workdir, verbose=False)
    X = df.select(fit.coefnames).to_numpy()
    mu, sd = X.mean(axis=0), X.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(0, len(fit.lambdas), 11):
            m = ElasticNet(alpha=fit.lambdas[i], l1_ratio=l1_ratio, tol=1e-14,
                           max_iter=200_000).fit((X - mu) / sd, df["y"].to_numpy())
            _close(fit.coef_path[i], m.coef_ / sd, 1e-7, f"elastic net at {i}")
            _close([fit.intercept_path[i]], [m.intercept_ - (m.coef_ / sd) @ mu], 1e-7,
                   "intercept")


@pytest.mark.parametrize("weighted", [False, True])
def test_ridge_matches_scikit_learn(workdir, weighted):
    """scikit-learn's Ridge minimizes sum w e^2 + alpha |b|^2: alpha = W * penalty."""
    from sklearn.linear_model import Ridge
    df, rhs = simulate_panel(seed=6)
    w = df["w"].to_numpy() if weighted else np.ones(len(df))
    fit = ridge_stream(f"y ~ {rhs}", df, weights="w" if weighted else None,
                       workdir=workdir, verbose=False)
    X = df.select(fit.coefnames).to_numpy()
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    for i in range(0, len(fit.lambdas), 9):
        m = Ridge(alpha=fit.lambdas[i] * w.sum(), solver="cholesky").fit(
            (X - mu) / sd, df["y"].to_numpy(), sample_weight=w)
        _close(fit.coef_path[i], m.coef_ / sd, 1e-8, f"ridge at {i}")


def test_glmnet_elastic_net_conversion(run_r, workdir):
    """docs/conventions.md: glmnet's elastic net (lambda, alpha), outcome sd s,
    is penalty = lambda (alpha + (1 - alpha)/s), l1_ratio = alpha / (alpha + (1 - alpha)/s)."""
    df, rhs = simulate_panel(seed=7)
    y = df["y"].to_numpy()
    s = y.std()
    alpha, lam_g = 0.4, np.geomspace(0.5, 0.005, 12)
    X = df.select([f"x{j}" for j in range(12)]).to_numpy()
    coef, _ = _glmnet_alpha(run_r, workdir, X, y, lam_g, alpha)
    ratio = alpha / (alpha + (1 - alpha) / s)
    for i, lam in enumerate(lam_g):
        fit = elastic_net_stream(f"y ~ {rhs}", df, l1_ratio=ratio,
                                 penalty=float(lam * (alpha + (1 - alpha) / s)),
                                 tol=TIGHT, workdir=workdir, verbose=False)
        _close(fit.coef_path[-1], coef[i, 1:], 1e-7, f"elastic net at lambda {lam}")


def _glmnet_alpha(run_r, workdir, X, y, lambdas, alpha):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "lambda.csv", lambdas)
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(glmnet))
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
fit <- glmnet(X, y, alpha = {alpha}, lambda = scan("lambda.csv", quiet = TRUE),
              control = list(thresh = 1e-18, maxit = 1e7))
write.csv(as.matrix(t(coef(fit))), "coef.csv", row.names = FALSE)
""", workdir)
    return np.loadtxt(workdir / "coef.csv", delimiter=",", skiprows=1), None
