"""The group lasso (groups=) against grpreg, and its invariances."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import elastic_net_stream, lasso_stream
from penalized_stream._folds import fold_of
from penalized_stream._groups import assign, factor_key

from .conftest import demean


def _factor_panel(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.choice(list("abcdef"), n)
    q = rng.choice(list("uvw"), n, p=[0.6, 0.3, 0.1])
    h = rng.integers(1, 6, n)
    X = rng.standard_normal((n, 4)) * [1.0, 2.0, 0.5, 1.5] + [0.0, 3.0, -1.0, 2.0]
    eff = {"a": 0.0, "b": 0.4, "c": -0.3, "d": 0.25, "e": 0.0, "f": 0.15}
    g = rng.integers(0, 60, n)
    y = (1.0 + 0.6 * X[:, 0] - 0.3 * X[:, 2] + np.array([eff[v] for v in r])
         + 0.1 * (h == 3) + 0.02 * g + 1.2 * rng.standard_normal(n))
    return pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "x3": X[:, 3],
                         "r": r, "q": q, "h": h, "g": g, "y": y})


FML = "y ~ x0 + x1 + x2 + x3 + C(r) + C(q) + i(h)"


def _design_matrix(fit, df):
    return df.select([fit._exprs[nm].alias(nm) for nm in fit.coefnames]).to_numpy()


def _grpreg(run_r, workdir, X, y, group, lambdas, alpha=1.0, foldid=None):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "group.csv", group, fmt="%d")
    np.savetxt(workdir / "lambda.csv", lambdas)
    cv = ""
    if foldid is not None:
        np.savetxt(workdir / "fold.csv", foldid + 1, fmt="%d")
        cv = f"""
cv <- cv.grpreg(X, y, group = group, lambda = lam, alpha = {alpha}, eps = 1e-12,
                max.iter = 1e8, fold = scan("fold.csv", quiet = TRUE))
write.csv(data.frame(cve = cv$cve), "cv.csv", row.names = FALSE)
"""
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(grpreg))
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
group <- scan("group.csv", quiet = TRUE); lam <- scan("lambda.csv", quiet = TRUE)
fit <- grpreg(X, y, group = group, lambda = lam, alpha = {alpha}, eps = 1e-12,
              max.iter = 1e8)
write.csv(t(as.matrix(coef(fit))), "coef.csv", row.names = FALSE)
write.csv(data.frame(df = fit$df), "df.csv", row.names = FALSE)
{cv}""", workdir)
    coef = np.loadtxt(workdir / "coef.csv", delimiter=",", skiprows=1)
    df = np.loadtxt(workdir / "df.csv", delimiter=",", skiprows=1)
    cve = (np.loadtxt(workdir / "cv.csv", delimiter=",", skiprows=1)
           if foldid is not None else None)
    return coef, df, cve


def _close(a, b, tol, what):
    err = np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(b).max(), 1e-12)
    assert err < tol, f"{what}: relative difference {err:.2e}"


def _r_groups(fit):
    """grpreg's group vector: 1, 2, ... in order; 0 for unpenalized."""
    labels = [fit.groups[nm] for nm in fit.coefnames]
    order = {lab: i + 1 for i, lab in enumerate(dict.fromkeys(
        lab for nm, lab in zip(fit.coefnames, labels, strict=True)
        if nm not in fit.unpenalized))}
    return np.array([0 if nm in fit.unpenalized else order[lab]
                     for nm, lab in zip(fit.coefnames, labels, strict=True)])


def test_matches_grpreg(run_r, workdir):
    df = _factor_panel(seed=1)
    fit = lasso_stream(FML, df, groups="factors", tol=1e-20, workdir=workdir, verbose=False)
    X = _design_matrix(fit, df)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    coef, gdf, cve = _grpreg(run_r, workdir, X, df["y"].to_numpy(), _r_groups(fit),
                             fit.lambdas, 1.0, foldid)
    _close(fit.intercept_path, coef[:, 0], 1e-7, "intercepts")
    _close(fit.coef_path, coef[:, 1:], 1e-7, "coefficients")
    _close(fit.df, gdf - 1, 1e-6, "degrees of freedom")      # grpreg counts the intercept
    _close(fit.cv_mean, cve, 1e-8, "cross-validated error")


def _kkt(fit, df, which):
    """The largest violation of the group elastic net's optimality conditions
    at path index `which`, in orthonormalized coordinates: an active group's
    gradient equals lam w (a b/|b| + (1 - a) b), an inactive one's is at most
    lam a w in norm."""
    from penalized_stream._fit import full_moments, penalty_factors
    from penalized_stream._groups import assign
    from penalized_stream._solver import group_basis
    m = full_moments(fit._cp, True)
    ids = assign(fit.coefnames, "factors", fit.unpenalized)[1]
    gb = group_basis(m, ids, penalty_factors(fit.coefnames, fit.unpenalized))
    lam, a = fit.lambdas[which], fit.l1_ratio
    bt = np.linalg.pinv(gb.T) @ (fit.coef_path[which] * m.scale)
    grad = gb.c - gb.C @ bt
    worst = 0.0
    for i, w in enumerate(gb.weights):
        s, e = gb.starts[i], gb.starts[i + 1]
        b, gr = bt[s:e], grad[s:e]
        nb_ = np.linalg.norm(b)
        if nb_ > 0:
            worst = max(worst, np.abs(gr - lam * w * (a * b / nb_ + (1 - a) * b)).max())
        else:
            worst = max(worst, np.linalg.norm(gr) - lam * a * w)
    return worst


def test_group_elastic_net_solves_its_objective(run_r, workdir):
    """The group elastic net satisfies its optimality conditions all along the
    path. grpreg's (alpha < 1) does not always: its strong rule and KKT checks
    compare a group's gradient with lam * m rather than lam * alpha * m, so a
    group whose gradient is between the two is kept out. Where the two select
    the same groups, they agree."""
    df = _factor_panel(seed=1)
    fit = elastic_net_stream(FML, df, l1_ratio=0.5, groups="factors", tol=1e-20,
                             workdir=workdir, verbose=False)
    scale = np.abs(fit.coef_path).max()
    for i in range(0, len(fit.lambdas), 3):
        assert _kkt(fit, df, i) < 1e-8 * max(scale, 1.0), f"KKT violated at {i}"
    X = _design_matrix(fit, df)
    coef, _, _ = _grpreg(run_r, workdir, X, df["y"].to_numpy(), _r_groups(fit),
                         fit.lambdas, 0.5)
    same = [i for i in range(len(fit.lambdas))
            if ((fit.coef_path[i] != 0) == (coef[i, 1:] != 0)).all()]
    assert len(same) > len(fit.lambdas) // 2
    _close(fit.coef_path[same], coef[same, 1:], 1e-7, "coefficients on the same support")


def test_unpenalized_group_matches_grpreg_group_zero(run_r, workdir):
    df = _factor_panel(seed=2)
    fit = lasso_stream(FML, df, groups="factors", unpenalized=["x1"], tol=1e-20,
                       workdir=workdir, verbose=False)
    X = _design_matrix(fit, df)
    coef, _, _ = _grpreg(run_r, workdir, X, df["y"].to_numpy(), _r_groups(fit),
                         fit.lambdas)
    _close(fit.coef_path, coef[:, 1:], 1e-7, "coefficients")
    assert (fit.coef_path[:, fit.coefnames.index("x1")] != 0).all()


def test_fixed_effect_is_grpreg_on_demeaned_data(run_r, workdir):
    df = _factor_panel(seed=3)
    fit = lasso_stream(FML + " | g", df, groups="factors", tol=1e-20, fixef_rm="none",
                       workdir=workdir, verbose=False)
    X = _design_matrix(fit, df)
    tmp = df.with_columns([pl.Series(nm, X[:, j]) for j, nm in enumerate(fit.coefnames)])
    R = demean(tmp, ["y", *fit.coefnames], ["g"])
    coef, _, _ = _grpreg(run_r, workdir, R[:, 1:], R[:, 0], _r_groups(fit), fit.lambdas)
    _close(fit.coef_path, coef[:, 1:], 1e-6, "coefficients")


def test_selection_does_not_depend_on_the_reference_level(workdir):
    """A group is orthonormalized, so recoding a factor changes its
    coefficients but not which groups are selected, nor the fitted values."""
    df = _factor_panel(seed=4)
    relabel = {"a": "z", "b": "b", "c": "c", "d": "d", "e": "e", "f": "f"}  # a -> last
    df2 = df.with_columns(pl.col("r").replace_strict(relabel))
    a = lasso_stream(FML, df, groups="factors", tol=1e-20, workdir=workdir, verbose=False)
    b = lasso_stream(FML, df2, groups="factors", tol=1e-20, workdir=workdir, verbose=False)
    sel = lambda f: [sorted({f.groups[n] for n in f.selected(i)}) for i in range(0, 100, 7)]  # noqa: E731
    assert sel(a) == sel(b)
    for i in (10, 40, 80):
        np.testing.assert_allclose(a.predict(which=i).collect()["xb"],
                                   b.predict(df2, which=i).collect()["xb"], rtol=1e-7,
                                   atol=1e-9)


def test_singleton_groups_are_the_lasso(workdir):
    df = _factor_panel(seed=5)
    fml = "y ~ x0 + x1 + x2 + x3"
    a = lasso_stream(fml, df, groups="factors", tol=1e-20, workdir=workdir, verbose=False)
    b = lasso_stream(fml, df, tol=1e-20, workdir=workdir, verbose=False)
    np.testing.assert_allclose(a.lambdas, b.lambdas)
    np.testing.assert_allclose(a.coef_path, b.coef_path, atol=1e-9)
    np.testing.assert_allclose(a.cv_mean, b.cv_mean, rtol=1e-9)


def test_group_dict_report_and_exact_cv(workdir):
    df = _factor_panel(seed=6)
    groups = {"scale": ["x0", "x1"]}
    fit = lasso_stream("y ~ x0 + x1 + x2 + x3 | g + h", df, groups=groups,
                       cv_fixed_effects="refit", n_lambdas=20, workdir=workdir,
                       verbose=False)
    assert fit.groups["x0"] == fit.groups["x1"] == "scale" and fit.groups["x2"] == "x2"
    path = fit.coef_path
    assert ((path[:, 0] == 0) == (path[:, 1] == 0)).all()       # in or out together
    assert fit.cv_fixed_effects == "refit" and fit.cv_mean is not None
    assert "group" in fit.tidy().columns
    assert "groups" in fit.summary_text()


def test_group_errors(workdir):
    df = _factor_panel(seed=7)
    with pytest.raises(ValueError, match="rigorous"):
        lasso_stream(FML, df, groups="factors", penalty="rigorous", workdir=workdir,
                     verbose=False)
    with pytest.raises(ValueError, match="not a covariate"):
        lasso_stream(FML, df, groups={"g1": ["nope"]}, workdir=workdir, verbose=False)
    with pytest.raises(ValueError, match="unpenalized"):
        lasso_stream(FML, df, groups={"g1": ["x0"]}, unpenalized=["x0"], workdir=workdir,
                     verbose=False)
    with pytest.raises(ValueError, match="groups must be"):
        lasso_stream(FML, df, groups="levels", workdir=workdir, verbose=False)


def test_factor_keys():
    assert factor_key("C(r)[T.b]") == "C(r)" and factor_key("h::3") == "i(h)"
    assert factor_key("h::3:x0") == "i(h, x0)" and factor_key("q[T.v]") == "q"
    assert factor_key("C(r)[a]:C(q)[T.v]") == "C(r):C(q)" and factor_key("x0") == "x0"
    labels, ids = assign(["x0", "C(r)[T.b]", "C(r)[T.c]"], "factors", [])
    assert labels == ["x0", "C(r)", "C(r)"] and list(ids) == [0, 1, 1]
