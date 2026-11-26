"""The penalized logit against glmnet (binomial) and hdm's rlassologit.

The coefficients agree to about 1e-6: on correlated covariates the
objective is flat enough that solutions equal to machine precision in the
objective differ by 1e-7 in the coefficients."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import elastic_net_logit_stream, etable, lasso_logit_stream
from penalized_stream._folds import fold_of

TIGHT = {"tol": 1e-14}
SOLVERS = ["streaming", "in_memory"]


def _logit_data(n=2000, k=15, seed=0, n_groups=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X = X * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 1, k)
    eta = -0.4 + 0.9 * X[:, 0] - 0.6 * X[:, 4] + 0.4 * X[:, 9]
    cols = {f"x{j}": X[:, j] for j in range(k)}
    if n_groups:
        g = rng.integers(0, n_groups, n)
        eta = eta + rng.normal(0, 0.6, n_groups)[g]
        cols["g"] = g
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(np.int64)
    w = rng.uniform(0.5, 2.0, n)
    return pl.DataFrame(cols | {"y": y, "w": w}), " + ".join(f"x{j}" for j in range(k))


def _glmnet(run_r, workdir, df, k, lambdas, *, fe=False, foldid=None, alpha=1.0,
            standardize=True, weights=False):
    X = df.select([f"x{j}" for j in range(k)]).to_numpy()
    if fe:
        G = int(df["g"].max()) + 1
        D = np.zeros((len(df), G))
        D[np.arange(len(df)), df["g"].to_numpy()] = 1.0
        X = np.hstack([D, X])
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", df["y"].to_numpy())
    np.savetxt(workdir / "w.csv", df["w"].to_numpy())
    p = X.shape[1]
    # glmnet rescales the penalty factors to sum to the number of columns
    lam = np.asarray(lambdas) * (k / p if fe else 1.0)
    np.savetxt(workdir / "lam.csv", lam)
    if foldid is not None:
        np.savetxt(workdir / "fold.csv", foldid + 1, fmt="%d")
    pf = f"c(rep(0, {p - k}), rep(1, {k}))" if fe else "rep(1, ncol(X))"
    args = (f"family = 'binomial', lambda = lam, alpha = {alpha}, "
            f"standardize = {'TRUE' if standardize else 'FALSE'}, "
            f"intercept = {'FALSE' if fe else 'TRUE'}, penalty.factor = {pf}, "
            "thresh = 1e-14, maxit = 1e7" + (", weights = w" if weights else ""))
    cv = foldid is not None
    run_r(f"""
suppressMessages(library(glmnet))
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
w <- scan("w.csv", quiet = TRUE); lam <- scan("lam.csv", quiet = TRUE)
{"fid <- scan('fold.csv', quiet = TRUE)" if cv else ""}
fit <- {"cv.glmnet(X, y, foldid = fid, type.measure = 'deviance', " if cv else "glmnet(X, y, "}{args})
g <- {"fit$glmnet.fit" if cv else "fit"}
write.table(t(as.matrix(coef(g))), "B.csv", sep = ",", row.names = FALSE, col.names = FALSE)
{"write.csv(data.frame(cvm = fit$cvm, cvsd = fit$cvsd), 'cv.csv', row.names = FALSE)"
 if cv else ""}
""", workdir)
    B = np.loadtxt(workdir / "B.csv", delimiter=",", ndmin=2)
    cvres = (np.genfromtxt(workdir / "cv.csv", delimiter=",", names=True) if cv else None)
    if fe:
        return B[:, -k:], B[:, 1:-k], cvres
    return B[:, 1:], B[:, 0], cvres


@pytest.mark.parametrize("solver", SOLVERS)
def test_cv_path_matches_glmnet(run_r, workdir, solver):
    df, rhs = _logit_data(seed=1)
    fit = lasso_logit_stream(f"y ~ {rhs}", df, workdir=workdir, solver=solver, **TIGHT)
    assert fit.diagnostics["solver"] == solver
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, a0, cv = _glmnet(run_r, workdir, df, 15, fit.lambdas, foldid=foldid)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.intercept_path, a0, atol=1e-6)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-7)
    np.testing.assert_allclose(fit.cv_se, cv["cvsd"], rtol=1e-6)
    assert fit.penalty_rule == "lambda_min"
    # streamed: a pass or two per penalty, shared by the six models; in
    # memory: the setup's pass
    assert fit.diagnostics["passes"] < (4 * len(fit.lambdas) if solver == "streaming" else 3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_fixed_effect_matches_glmnet_with_dummies(run_r, workdir, solver):
    df, rhs = _logit_data(n=3000, seed=2, n_groups=12)
    fit = lasso_logit_stream(f"y ~ {rhs} | g", df, standardize=False, workdir=workdir,
                             solver=solver, **TIGHT)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, A, cv = _glmnet(run_r, workdir, df, 15, fit.lambdas, fe=True, foldid=foldid,
                       standardize=False)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.effects, A[fit.index], atol=1e-6)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-6)
    assert fit.fixef().height == 12 and fit.n_levels == {"g": 12}


@pytest.mark.parametrize("solver", SOLVERS)
def test_weights_and_elastic_net_match_glmnet(run_r, workdir, solver):
    df, rhs = _logit_data(seed=3)
    fit = lasso_logit_stream(f"y ~ {rhs}", df, weights="w", penalty="bic", workdir=workdir,
                             solver=solver, **TIGHT)
    B, a0, _ = _glmnet(run_r, workdir, df, 15, fit.lambdas, weights=True)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.intercept_path, a0, atol=1e-6)
    en = elastic_net_logit_stream(f"y ~ {rhs}", df, l1_ratio=0.5, penalty="aic",
                                  n_lambdas=30, workdir=workdir, solver=solver, **TIGHT)
    B, a0, _ = _glmnet(run_r, workdir, df, 15, en.lambdas, alpha=0.5)
    np.testing.assert_allclose(en.coef_path, B, atol=1e-6)
    assert en.method == "Elastic net logit" and en.penalty_rule == "aic"


def test_rigorous_matches_rlassologit(run_r, workdir):
    df, rhs = _logit_data(n=3000, k=40, seed=4)
    fit = lasso_logit_stream(f"y ~ {rhs}", df, penalty="rigorous", workdir=workdir, **TIGHT)
    X = df.select([f"x{j}" for j in range(40)]).to_numpy()
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", df["y"].to_numpy())
    run_r(f"""
suppressMessages({{library(hdm); library(glmnet)}})
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
n <- nrow(X)
r <- rlassologit(X, y, post = FALSE, penalty = list(c = 1.1, gamma = 0.1 / log(n)))
g <- glmnet(X, y, family = "binomial", lambda = r$lambda0 / (2 * n), thresh = 1e-14,
            maxit = 1e7)
write.csv(data.frame(hdm = r$coefficients, tight = as.vector(coef(g)),
                     lambda0 = r$lambda0), "r.csv", row.names = FALSE)
""", workdir)
    ref = np.genfromtxt(workdir / "r.csv", delimiter=",", names=True)
    ours = np.array(list(fit.coef().values()))
    assert fit.diagnostics["rigorous"]["lambda0_hdm"] == pytest.approx(ref["lambda0"][0],
                                                                         rel=1e-12)
    np.testing.assert_allclose(ours, ref["tight"], atol=1e-6)
    np.testing.assert_allclose(ours, ref["hdm"], atol=1e-3)       # glmnet's default thresh
    assert set(fit.selected()) == {f"x{j}" for j in np.flatnonzero(ref["hdm"][1:])}


def test_behavior(workdir):
    df, rhs = _logit_data(n=4000, seed=5, n_groups=30)
    fit = lasso_logit_stream(f"y ~ {rhs} | g", df, penalty="cv_1se", unpenalized="x1",
                             workdir=workdir)
    assert "x1" in fit.selected() and {"x0", "x4"} <= set(fit.selected())
    pred = fit.predict().collect()
    assert pred["probability"].is_between(0, 1).all() and pred.height == len(df)
    assert "deviance" in fit.summary_text() and fit.summary_dict()["family"] == "binomial"
    assert "CV deviance" in etable(fit, type="md")
    assert fit.cv()["cv_mean"].len() == len(fit.lambdas)
    # a value: the warm-start path down to it
    val = lasso_logit_stream(f"y ~ {rhs} | g", df, penalty=0.02, workdir=workdir)
    assert val.penalty == 0.02 and val.penalty_rule == "given"
    # a group whose outcome never varies is dropped
    df2 = df.with_columns(pl.when(pl.col("g") == 0).then(1).otherwise(pl.col("y")).alias("y"))
    with pytest.warns(UserWarning, match="never varies"):
        sep = lasso_logit_stream(f"y ~ {rhs} | g", df2, penalty="bic", workdir=workdir)
    assert sep.diagnostics["separation"]["levels"] == 1 and sep.n_levels == {"g": 29}


def test_auto_solver(workdir, monkeypatch):
    import penalized_stream._inmemory_glm as ig
    df, rhs = _logit_data(n=500, seed=7)
    kw = dict(penalty="aic", n_lambdas=5, workdir=workdir)
    assert lasso_logit_stream(f"y ~ {rhs}", df, **kw).diagnostics["solver"] == "in_memory"
    # the models' per-row state larger than the cache, or than the cap on it:
    # streamed
    monkeypatch.setattr(ig, "last_level_cache_bytes", lambda: 1024)
    assert lasso_logit_stream(f"y ~ {rhs}", df, **kw).diagnostics["solver"] == "streaming"
    monkeypatch.setattr(ig, "last_level_cache_bytes", lambda: 2 ** 30)
    monkeypatch.setattr(ig, "MAX_STATE_BYTES", 1024)
    assert lasso_logit_stream(f"y ~ {rhs}", df, **kw).diagnostics["solver"] == "streaming"
    # unless the design is wide
    monkeypatch.setattr(ig, "WIDE_COLUMNS", 10)
    assert lasso_logit_stream(f"y ~ {rhs}", df, **kw).diagnostics["solver"] == "in_memory"
    with pytest.raises(ValueError, match="solver must be"):
        lasso_logit_stream(f"y ~ {rhs}", df, solver="fast", **kw)


def test_errors(workdir):
    df, rhs = _logit_data(n=500, seed=6, n_groups=5)
    with pytest.raises(ValueError, match="cannot be made of the fixed effect"):
        lasso_logit_stream(f"y ~ {rhs} | g", df, fold_by="g", workdir=workdir)
    with pytest.raises(ValueError, match="at most one fixed effect"):
        lasso_logit_stream(f"y ~ {rhs} | g + x1", df, workdir=workdir)
    with pytest.raises(ValueError, match="0s and 1s"):
        lasso_logit_stream(f"x0 ~ {rhs}", df.drop("x0").with_columns(x0=pl.col("x1")),
                           workdir=workdir)
    with pytest.raises(ValueError, match="l1_ratio=1"):
        elastic_net_logit_stream(f"y ~ {rhs}", df, penalty="rigorous", workdir=workdir)
