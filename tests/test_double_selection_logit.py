"""Post-double-selection for a binary outcome against an R reference of the
same algorithm (glmnet's lasso logit, hdm's rlasso on the weighted data, and
glm), and its behavior."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import double_selection_logit_stream


def _pds_data(n=3000, k=30, seed=0, theta=0.6, n_groups=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 1, k)
    d = 0.5 * X[:, 0] - 0.4 * X[:, 3] + 0.3 * X[:, 7] + rng.standard_normal(n)
    eta = -0.2 + theta * d + 0.7 * X[:, 0] - 0.5 * X[:, 5] + 0.3 * X[:, 11]
    cols = {f"x{j}": X[:, j] for j in range(k)}
    if n_groups:
        g = rng.integers(0, n_groups, n)
        eta = eta + rng.normal(0, 0.5, n_groups)[g]
        cols["g"] = g
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(np.int64)
    return pl.DataFrame(cols | {"y": y, "d": d}), " + ".join(f"x{j}" for j in range(k))


def test_matches_r_reference(run_r, workdir):
    df, controls = _pds_data(seed=1)
    fit = double_selection_logit_stream("y ~ d", df, controls=controls, vcov="iid", tol=1e-12,
                                        workdir=workdir)
    X = df.select([f"x{j}" for j in range(30)]).to_numpy()
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", df["y"].to_numpy())
    np.savetxt(workdir / "d.csv", df["d"].to_numpy())
    run_r(f"""
suppressMessages({{library(hdm); library(glmnet)}})
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); colnames(X) <- paste0("x", 0:29)
y <- scan("y.csv", quiet = TRUE); d <- scan("d.csv", quiet = TRUE)
n <- nrow(X); p <- ncol(X)
# 1: the lasso logit with d unpenalized (glmnet rescales the penalty factors
# to sum to the number of columns), then the logit on d and the selected
lam <- 1.1 * qnorm(1 - 0.1 / log(n) / (2 * p)) / (4 * sqrt(n))
l1 <- glmnet(cbind(d, X), y, family = "binomial", lambda = lam * p / (p + 1),
             penalty.factor = c(0, rep(1, p)), thresh = 1e-14, maxit = 1e7)
I1 <- as.vector(coef(l1))[-(1:2)] != 0
r1 <- glm(y ~ d + X[, I1, drop = FALSE], family = binomial)
h <- fitted(r1) * (1 - fitted(r1)); f <- sqrt(h)
# 2: the weighted lasso of d on X, centered by h-weighted means
u <- sweep(X, 2, colSums(X * h) / sum(h)) * f
v <- (d - sum(d * h) / sum(h)) * f
l2 <- rlasso(u, v, intercept = FALSE, post = TRUE,
             penalty = list(homoscedastic = FALSE, X.dependent.lambda = FALSE, c = 1.1,
                            gamma = 0.1 * p / max(n, p * log(n))))
I2 <- l2$index
# 3: the logit on d and the union
I <- I1 | I2
r3 <- glm(y ~ d + X[, I, drop = FALSE], family = binomial)
write.csv(data.frame(est = coef(r3)[2], se = sqrt(vcov(r3)[2, 2])), "est.csv",
          row.names = FALSE)
writeLines(colnames(X)[I1], "I1.txt"); writeLines(colnames(X)[I2], "I2.txt")
""", workdir)
    ref = np.genfromtxt(workdir / "est.csv", delimiter=",", names=True)
    I1 = [s for s in (workdir / "I1.txt").read_text().split() if s]
    I2 = [s for s in (workdir / "I2.txt").read_text().split() if s]
    ds = fit.double_selection
    assert ds.selected["y"] == I1
    assert ds.selected["d"] == I2
    est = fit.coef()["d"]
    assert est == pytest.approx(float(ref["est"]), rel=1e-6)
    # the iid variance has the factor (N - 1) / (N - K), as hdfe-stream's
    K = 2 + len(ds.union)
    N = len(df)
    se = float(fit.se[fit.coefnames.index("d")])
    assert se == pytest.approx(float(ref["se"]) * np.sqrt((N - 1) / (N - K)), rel=1e-5)


def test_fixed_effect_and_coverage(workdir):
    df, controls = _pds_data(n=6000, seed=2, n_groups=40)
    fit = double_selection_logit_stream("y ~ d | g", df, controls=controls,
                                        unpenalized="x2", workdir=workdir)
    ds = fit.double_selection
    assert "x2" in ds.union and {"x0", "x5"} <= set(ds.union)
    assert {"x0", "x3"} <= set(ds.selected["d"])
    lo, hi = fit.confint().select(pl.exclude(pl.String)).row(fit.coefnames.index("d"))
    assert lo < 0.6 < hi
    assert "x2" in fit.coefnames and fit.fml == "y ~ d | g"
    bic = double_selection_logit_stream("y ~ d", df, controls=controls, penalty="bic",
                                        workdir=workdir)
    assert bic.double_selection.penalty == "bic"


def test_errors(workdir):
    df, controls = _pds_data(n=500, seed=3)
    with pytest.raises(ValueError, match="cross-validation"):
        double_selection_logit_stream("y ~ d", df, controls=controls, penalty="cv",
                                      workdir=workdir)
    with pytest.raises(ValueError, match="both treatments and controls"):
        double_selection_logit_stream("y ~ d", df, controls="d + x1", workdir=workdir)
