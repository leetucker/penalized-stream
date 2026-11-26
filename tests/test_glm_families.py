"""The penalized probit and Poisson model: Poisson against glmnet
(``family = "poisson"``), and the probit, which glmnet does not fit, against
the unpenalized probit and the optimality conditions."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from hdfe_stream import feglm_stream
from hdfe_stream.core.newton import glm_design
from scipy import special

from penalized_stream import elastic_net_poisson_stream, lasso_poisson_stream, lasso_probit_stream
from penalized_stream._folds import fold_of

TIGHT = {"tol": 1e-14}
SOLVERS = ["streaming", "in_memory"]


def _data(family, n=2000, k=12, seed=0, n_groups=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X = X * rng.uniform(0.5, 1.5, k) + rng.uniform(-1, 1, k)
    eta = -0.2 + 0.5 * X[:, 0] - 0.4 * X[:, 4] + 0.3 * X[:, 9]
    cols = {f"x{j}": X[:, j] for j in range(k)}
    if n_groups:
        g = rng.integers(0, n_groups, n)
        eta = eta + rng.normal(0, 0.4, n_groups)[g]
        cols["g"] = g
    if family == "poisson":
        y = rng.poisson(np.exp(eta - 0.3)).astype(np.int64)
    else:
        y = (rng.random(n) < special.ndtr(eta)).astype(np.int64)
    return pl.DataFrame(cols | {"y": y}), " + ".join(f"x{j}" for j in range(k))


def _glmnet_poisson(run_r, workdir, df, k, lambdas, *, fe=False, foldid=None, alpha=1.0,
                    standardize=True):
    X = df.select([f"x{j}" for j in range(k)]).to_numpy()
    if fe:
        G = int(df["g"].max()) + 1
        D = np.zeros((len(df), G))
        D[np.arange(len(df)), df["g"].to_numpy()] = 1.0
        X = np.hstack([D, X])
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", df["y"].to_numpy())
    p = X.shape[1]
    lam = np.asarray(lambdas) * (k / p if fe else 1.0)  # glmnet rescales the factors
    np.savetxt(workdir / "lam.csv", lam)
    if foldid is not None:
        np.savetxt(workdir / "fold.csv", foldid + 1, fmt="%d")
    pf = f"c(rep(0, {p - k}), rep(1, {k}))" if fe else "rep(1, ncol(X))"
    args = (f"family = 'poisson', lambda = lam, alpha = {alpha}, "
            f"standardize = {'TRUE' if standardize else 'FALSE'}, "
            f"intercept = {'FALSE' if fe else 'TRUE'}, penalty.factor = {pf}, "
            "thresh = 1e-14, maxit = 1e7")
    cv = foldid is not None
    run_r(f"""
suppressMessages(library(glmnet))
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
lam <- scan("lam.csv", quiet = TRUE)
{"fid <- scan('fold.csv', quiet = TRUE)" if cv else ""}
fit <- {"cv.glmnet(X, y, foldid = fid, type.measure = 'deviance', " if cv else "glmnet(X, y, "}{args})
g <- {"fit$glmnet.fit" if cv else "fit"}
write.table(t(as.matrix(coef(g))), "B.csv", sep = ",", row.names = FALSE, col.names = FALSE)
{"write.csv(data.frame(cvm = fit$cvm, cvsd = fit$cvsd), 'cv.csv', row.names = FALSE)"
 if cv else ""}
""", workdir)
    B = np.loadtxt(workdir / "B.csv", delimiter=",", ndmin=2)
    cvres = np.genfromtxt(workdir / "cv.csv", delimiter=",", names=True) if cv else None
    if fe:
        return B[:, -k:], B[:, 1:-k], cvres
    return B[:, 1:], B[:, 0], cvres


@pytest.mark.parametrize("solver", SOLVERS)
def test_poisson_cv_path_matches_glmnet(run_r, workdir, solver):
    df, rhs = _data("poisson", seed=1)
    fit = lasso_poisson_stream(f"y ~ {rhs}", df, n_lambdas=40, workdir=workdir,
                               solver=solver, **TIGHT)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, a0, cv = _glmnet_poisson(run_r, workdir, df, 12, fit.lambdas, foldid=foldid)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.intercept_path, a0, atol=1e-6)
    # the held-out deviance is glmnet's (against the saturated model)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-6)
    np.testing.assert_allclose(fit.cv_se, cv["cvsd"], rtol=1e-5)
    assert fit.method == "Lasso Poisson"
    pred = fit.predict(df).collect()
    np.testing.assert_allclose(pred["mean"].to_numpy(), np.exp(pred["xb"].to_numpy()))


@pytest.mark.parametrize("solver", SOLVERS)
def test_poisson_fixed_effect_and_elastic_net_match_glmnet(run_r, workdir, solver):
    df, rhs = _data("poisson", n=3000, seed=2, n_groups=10)
    fit = lasso_poisson_stream(f"y ~ {rhs} | g", df, standardize=False, n_lambdas=30,
                               workdir=workdir, solver=solver, **TIGHT)
    B, A, _ = _glmnet_poisson(run_r, workdir, df, 12, fit.lambdas, fe=True,
                              standardize=False)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.effects, A[fit.index], atol=1e-6)
    en = elastic_net_poisson_stream(f"y ~ {rhs}", df, l1_ratio=0.5, n_lambdas=30,
                                    workdir=workdir, solver=solver, **TIGHT)
    B, a0, _ = _glmnet_poisson(run_r, workdir, df, 12, en.lambdas, alpha=0.5)
    np.testing.assert_allclose(en.coef_path, B, atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("fe", [False, True])
def test_probit_without_penalty_is_the_probit(fe, workdir, solver):
    df, rhs = _data("probit", seed=3, n_groups=8 if fe else 0)
    fml = f"y ~ {rhs}" + (" | g" if fe else "")
    fit = lasso_probit_stream(fml, df, penalty=0.0, workdir=workdir, solver=solver, **TIGHT)
    ref = feglm_stream(fml, df, "probit", verbose=False, iwls_tol=1e-14, iwls_maxiter=100)
    b = dict(zip(ref.coefnames, ref.beta, strict=True))
    np.testing.assert_allclose(fit.coef_path[-1], [b[nm] for nm in fit.coefnames],
                               rtol=1e-6, atol=1e-8)
    if not fe:
        np.testing.assert_allclose(fit.intercept_path[-1], b["Intercept"], atol=1e-7)
    assert fit.method == "Lasso probit"
    pred = fit.predict(df).collect()
    np.testing.assert_allclose(pred["probability"].to_numpy(),
                               special.ndtr(pred["xb"].to_numpy()), rtol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("family", ["probit", "poisson"])
def test_optimality_at_the_chosen_penalty(family, workdir, solver):
    """The lasso's conditions at the chosen penalty, from the gradient of a
    pass at the fit: |g_j| / W = lambda s_j for a selected covariate (with the
    sign of its coefficient), at most lambda s_j otherwise, and zero for the
    intercept."""
    df, rhs = _data(family, seed=4)
    fn = lasso_probit_stream if family == "probit" else lasso_poisson_stream
    fit = fn(f"y ~ {rhs}", df, penalty="cv", workdir=workdir, solver=solver, **TIGHT)
    ld = glm_design(f"y ~ {rhs}", df, family=family, workdir=workdir)
    i = fit.index
    b = fit.coef_path[i]
    mom = ld.newton_pass(b, np.array([fit.intercept_path[i]]), information=False)
    W, lam, s = float(ld.weight_sum), fit.penalty, fit.diagnostics["scale"]
    g = mom.gradient[0] / W
    on = b != 0
    assert on.any() and not on.all()
    np.testing.assert_allclose(g[on], lam * s[on] * np.sign(b[on]), rtol=1e-5, atol=1e-9)
    assert np.all(np.abs(g[~on]) <= lam * s[~on] * (1 + 1e-6))
    assert abs(mom.effects_gradient[0, 0] / W) < 1e-9
    ld.cleanup()


def test_rigorous_is_the_logits_only(workdir):
    df, rhs = _data("poisson")
    with pytest.raises(ValueError, match="plug-in penalty"):
        lasso_poisson_stream(f"y ~ {rhs}", df, penalty="rigorous", workdir=workdir)
    with pytest.raises(ValueError, match="nonnegative"):
        lasso_poisson_stream(f"y ~ {rhs}", df.with_columns(pl.col("y") - 5),
                             workdir=workdir)
