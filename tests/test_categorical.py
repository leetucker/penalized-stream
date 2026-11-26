"""The penalized multinomial logit against glmnet (multinomial, ungrouped)
and the ordered logit and probit against ordinalNet (parallel cumulative
model).

The coefficients agree to about 1e-6, as for the binary logit: on correlated
covariates the objective is flat enough that solutions equal to machine
precision in the objective differ by 1e-7 in the coefficients."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

pytest.importorskip("logit_stream.core", reason="needs logit-stream 0.8.0")

from penalized_stream import (  # noqa: E402
    elastic_net_mlogit_stream,
    elastic_net_ologit_stream,
    etable,
    lasso_mlogit_stream,
    lasso_ologit_stream,
    lasso_oprobit_stream,
)
from penalized_stream._folds import fold_of  # noqa: E402

TIGHT = {"tol": 1e-14}
SOLVERS = ["streaming", "in_memory"]
K = 10


def _data(n=2000, k=K, seed=0, n_groups=0):
    """Correlated covariates; a three-level unordered outcome `ym` and a
    four-level ordered outcome `yo`, with group effects when `n_groups`."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X = X * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 1, k)
    B = np.zeros((k, 3))
    B[0] = [0.8, -0.4, 0.0]
    B[3] = [0.0, 0.6, -0.6]
    B[7] = [0.5, 0.5, 0.0]
    E = X @ B + np.array([0.2, -0.1, 0.0])
    lat = 0.7 * X[:, 0] - 0.5 * X[:, 5] + 0.3 * X[:, 8]
    cols = {f"x{j}": X[:, j] for j in range(k)}
    if n_groups:
        g = rng.integers(0, n_groups, n)
        E = E + rng.normal(0, 0.6, (n_groups, 3))[g]
        lat = lat + rng.normal(0, 0.6, n_groups)[g]
        cols["g"] = g
    P = np.exp(E - E.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    ym = (P.cumsum(axis=1) > rng.random(n)[:, None]).argmax(axis=1)
    yo = np.searchsorted([-1.0, 0.3, 1.5], lat + rng.logistic(size=n))
    w = rng.uniform(0.5, 2.0, n)
    return (pl.DataFrame(cols | {"ym": ym, "yo": yo, "w": w}),
            " + ".join(f"x{j}" for j in range(k)))


def _design(df, k, fe):
    X = df.select([f"x{j}" for j in range(k)]).to_numpy()
    if fe:
        G = int(df["g"].max()) + 1
        D = np.zeros((len(df), G))
        D[np.arange(len(df)), df["g"].to_numpy()] = 1.0
        X = np.hstack([D, X])
    return X


def _glmnet(run_r, workdir, df, k, lambdas, *, fe=False, foldid=None, alpha=1.0,
            standardize=True, weights=False, grouped=False):
    """glmnet's multinomial path at `lambdas`: (B (L, J, k), a0 (L, J) or the
    dummies' coefficients (L, J, G), cv)."""
    X = _design(df, k, fe)
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", df["ym"].to_numpy(), fmt="%d")
    np.savetxt(workdir / "w.csv", df["w"].to_numpy())
    p = X.shape[1]
    # glmnet rescales the penalty factors to sum to the number of columns
    np.savetxt(workdir / "lam.csv", np.asarray(lambdas) * (k / p if fe else 1.0))
    if foldid is not None:
        np.savetxt(workdir / "fold.csv", foldid + 1, fmt="%d")
    pf = f"c(rep(0, {p - k}), rep(1, {k}))" if fe else "rep(1, ncol(X))"
    kind = "grouped" if grouped else "ungrouped"
    args = (f"family = 'multinomial', type.multinomial = '{kind}', lambda = lam, "
            f"alpha = {alpha}, standardize = {'TRUE' if standardize else 'FALSE'}, "
            f"intercept = {'FALSE' if fe else 'TRUE'}, penalty.factor = {pf}, "
            "thresh = 1e-14, maxit = 1e7" + (", weights = w" if weights else ""))
    cv = foldid is not None
    run_r(f"""
suppressMessages(library(glmnet))
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- factor(scan("y.csv", quiet = TRUE))
w <- scan("w.csv", quiet = TRUE); lam <- scan("lam.csv", quiet = TRUE)
{"fid <- scan('fold.csv', quiet = TRUE)" if cv else ""}
fit <- {"cv.glmnet(X, y, foldid = fid, type.measure = 'deviance', " if cv else "glmnet(X, y, "}{args})
g <- {"fit$glmnet.fit" if cv else "fit"}
cf <- coef(g)
for (j in seq_along(cf)) write.table(t(as.matrix(cf[[j]])), sprintf("B%d.csv", j), sep = ",",
                                     row.names = FALSE, col.names = FALSE)
{"write.csv(data.frame(cvm = fit$cvm, cvsd = fit$cvsd), 'cv.csv', row.names = FALSE)"
 if cv else ""}
""", workdir)
    Bs = np.stack([np.loadtxt(workdir / f"B{j}.csv", delimiter=",", ndmin=2)
                   for j in (1, 2, 3)], axis=1)                       # (L, J, 1 + p)
    cvres = (np.genfromtxt(workdir / "cv.csv", delimiter=",", names=True) if cv else None)
    if fe:
        return Bs[:, :, -k:], Bs[:, :, 1:-k], cvres
    return Bs[:, :, 1:], Bs[:, :, 0], cvres


def _ours(fit):
    """(B (L, J, k), intercepts (L, J)) from a multinomial result."""
    L = len(fit.lambdas)
    return fit.coef_path.reshape(L, 3, -1), fit.intercept_path


def _differences(B):
    return B[:, 1:] - B[:, :1]


@pytest.mark.parametrize("solver", SOLVERS)
def test_multinomial_cv_path_matches_glmnet(run_r, workdir, solver):
    df, rhs = _data(seed=1)
    fit = lasso_mlogit_stream(f"ym ~ {rhs}", df, workdir=workdir, solver=solver, **TIGHT)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, a0, cv = _glmnet(run_r, workdir, df, K, fit.lambdas, foldid=foldid)
    ours, ic = _ours(fit)
    # three levels: the lasso's symmetric coefficients are unique; at the
    # smallest penalties the objective is flat enough that the in-memory
    # solver's solution, equal to glmnet's in the objective to 1e-14, differs
    # in one coefficient by 1e-6
    np.testing.assert_allclose(ours, B, atol=1e-6 if solver == "streaming" else 2e-6)
    np.testing.assert_allclose(ic, a0 - a0.mean(axis=1, keepdims=True), atol=1e-6)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-7)
    np.testing.assert_allclose(fit.cv_se, cv["cvsd"], rtol=1e-6)
    assert fit.penalty_rule == "lambda_min"
    if solver == "streaming":
        # a few reads per penalty (most without the information), shared by the six models
        assert fit.diagnostics["passes"] < 6 * len(fit.lambdas)


@pytest.mark.parametrize("solver", SOLVERS)
def test_multinomial_fixed_effect_matches_glmnet_with_dummies(run_r, workdir, solver):
    df, rhs = _data(n=3000, seed=2, n_groups=12)
    fit = lasso_mlogit_stream(f"ym ~ {rhs} | g", df, standardize=False,
                                         workdir=workdir, solver=solver, **TIGHT)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, A, cv = _glmnet(run_r, workdir, df, K, fit.lambdas, fe=True, foldid=foldid,
                       standardize=False)
    ours, _ = _ours(fit)
    np.testing.assert_allclose(_differences(ours), _differences(B), atol=1e-6)
    eff = fit.effects - fit.effects[:, :1]
    ref = A[fit.index].T                                                # (G, J)
    np.testing.assert_allclose(eff, ref - ref[:, :1], atol=1e-6)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-6)
    assert fit.fixef().columns[-3:] == ["effect_0", "effect_1", "effect_2"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_multinomial_weights_and_elastic_net_match_glmnet(run_r, workdir, solver):
    df, rhs = _data(seed=3)
    fit = lasso_mlogit_stream(f"ym ~ {rhs}", df, weights="w", penalty="bic",
                                         workdir=workdir, solver=solver, **TIGHT)
    B, a0, _ = _glmnet(run_r, workdir, df, K, fit.lambdas, weights=True)
    ours, _ = _ours(fit)
    np.testing.assert_allclose(ours, B, atol=1e-6)
    en = elastic_net_mlogit_stream(f"ym ~ {rhs}", df, l1_ratio=0.5,
                                              penalty="aic", n_lambdas=30, workdir=workdir,
                                              solver=solver, **TIGHT)
    B, _, _ = _glmnet(run_r, workdir, df, K, en.lambdas, alpha=0.5)
    np.testing.assert_allclose(_ours(en)[0], B, atol=1e-6)
    assert en.method == "Elastic net multinomial logit" and en.penalty_rule == "aic"


@pytest.mark.parametrize("solver", SOLVERS)
def test_grouped_matches_glmnet(run_r, workdir, solver):
    df, rhs = _data(seed=12)
    fit = lasso_mlogit_stream(f"ym ~ {rhs}", df, grouped=True, workdir=workdir, solver=solver, **TIGHT)
    foldid = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    B, _, cv = _glmnet(run_r, workdir, df, K, fit.lambdas, foldid=foldid, grouped=True)
    ours, _ = _ours(fit)
    np.testing.assert_allclose(ours, B, atol=1e-6)
    np.testing.assert_allclose(fit.cv_mean, cv["cvm"], rtol=1e-7)
    # a covariate is in for every level or none, and its coefficients sum to zero
    nz = ours != 0
    assert (nz.all(axis=1) | ~nz.any(axis=1)).all()
    assert np.abs(ours.sum(axis=1)).max() < 1e-10
    assert fit.method == "Lasso multinomial logit (grouped)"


@pytest.mark.parametrize("solver", SOLVERS)
def test_grouped_weights_elastic_net_and_fixed_effect_match_glmnet(run_r, workdir, solver):
    df, rhs = _data(seed=13)
    en = elastic_net_mlogit_stream(f"ym ~ {rhs}", df, l1_ratio=0.4, grouped=True,
                                   weights="w", penalty="bic", n_lambdas=30,
                                   workdir=workdir, solver=solver, **TIGHT)
    B, _, _ = _glmnet(run_r, workdir, df, K, en.lambdas, alpha=0.4, weights=True,
                      grouped=True)
    np.testing.assert_allclose(_ours(en)[0], B, atol=1e-6)
    df, rhs = _data(n=3000, seed=14, n_groups=12)
    fe = lasso_mlogit_stream(f"ym ~ {rhs} | g", df, grouped=True, penalty="aic",
                             n_lambdas=30, standardize=False, workdir=workdir, solver=solver, **TIGHT)
    B, _, _ = _glmnet(run_r, workdir, df, K, fe.lambdas, fe=True, standardize=False,
                      grouped=True)
    np.testing.assert_allclose(_ours(fe)[0], B, atol=1e-6)


def _ordinalnet(run_r, workdir, df, k, lambdas, *, link="logit", fe=False, alpha=1.0,
                standardize=True, weights=False):
    """ordinalNet's parallel cumulative path at `lambdas`: (slopes (L, k), in
    our sign, intercepts (L, J - 1) or the dummies' (L, G - 1))."""
    X = _design(df, k, fe)
    if fe:
        X = X[:, 1:]            # the intercepts carry the first group's location
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    y = df["yo"].to_numpy()
    w = df["w"].to_numpy() if weights else np.ones(len(df))
    Y = np.zeros((len(df), 4))
    Y[np.arange(len(df)), y] = w
    np.savetxt(workdir / "Y.csv", Y, delimiter=",")
    np.savetxt(workdir / "lam.csv", np.asarray(lambdas))
    p = X.shape[1]
    pf = f"c(rep(0, {p - k}), rep(1, {k}))" if fe else "rep(1, ncol(X))"
    run_r(f"""
suppressMessages(library(ordinalNet))
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE))
Y <- as.matrix(read.csv("Y.csv", header = FALSE)); lam <- scan("lam.csv", quiet = TRUE)
fit <- ordinalNet(X, Y, alpha = {alpha}, standardize = {'TRUE' if standardize else 'FALSE'},
                  penaltyFactors = {pf}, family = "cumulative", link = "{link}",
                  lambdaVals = lam, stopThresh = 0, threshOut = 1e-14, threshIn = 1e-14,
                  maxiterOut = 10000, maxiterIn = 10000)
write.table(fit$coefs, "B.csv", sep = ",", row.names = FALSE, col.names = FALSE)
""", workdir)
    C = np.loadtxt(workdir / "B.csv", delimiter=",", ndmin=2)       # (L, 3 + p)
    return -C[:, -k:], C[:, :3], C[:, 3:-k]


def test_ordered_logit_matches_ordinalnet(run_r, workdir):
    df, rhs = _data(seed=4)
    fit = lasso_ologit_stream(f"yo ~ {rhs}", df, penalty="bic", n_lambdas=30,
                                     workdir=workdir, **TIGHT)
    B, cuts, _ = _ordinalnet(run_r, workdir, df, K, fit.lambdas)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.cutpoints_path, cuts, atol=1e-6)
    assert fit.cutnames == ["cut1", "cut2", "cut3"]


def test_ordered_probit_weights_and_elastic_net_match_ordinalnet(run_r, workdir):
    df, rhs = _data(seed=5)
    fit = lasso_oprobit_stream(f"yo ~ {rhs}", df, penalty="aic", n_lambdas=30,
                                      workdir=workdir, **TIGHT)
    B, cuts, _ = _ordinalnet(run_r, workdir, df, K, fit.lambdas, link="probit")
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.cutpoints_path, cuts, atol=1e-6)
    # weights (ordinalNet's standardization ignores them: compare unstandardized)
    fit = lasso_oprobit_stream(f"yo ~ {rhs}", df, weights="w", penalty="aic",
                                      n_lambdas=30, standardize=False, workdir=workdir,
                                      **TIGHT)
    B, cuts, _ = _ordinalnet(run_r, workdir, df, K, fit.lambdas, link="probit", weights=True,
                             standardize=False)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    np.testing.assert_allclose(fit.cutpoints_path, cuts, atol=1e-6)
    en = elastic_net_ologit_stream(f"yo ~ {rhs}", df, l1_ratio=0.5, penalty="aic",
                                          n_lambdas=30, workdir=workdir, **TIGHT)
    B, _, _ = _ordinalnet(run_r, workdir, df, K, en.lambdas, alpha=0.5)
    np.testing.assert_allclose(en.coef_path, B, atol=1e-6)
    assert en.method == "Elastic net ordered logit"


def test_ordered_fixed_effect_matches_ordinalnet_with_dummies(run_r, workdir):
    df, rhs = _data(n=3000, seed=6, n_groups=12)
    fit = lasso_ologit_stream(f"yo ~ {rhs} | g", df, penalty="bic", n_lambdas=30,
                                     standardize=False, workdir=workdir, **TIGHT)
    B, cuts, D = _ordinalnet(run_r, workdir, df, K, fit.lambdas, fe=True, standardize=False)
    np.testing.assert_allclose(fit.coef_path, B, atol=1e-6)
    # ours: P(y <= j) = F(cut_j - x'b - a_g), cut1 = 0; theirs: F(c_j + d_g + x'b'),
    # d_0 = 0: a_g = -(c_1 + d_g), cut_j = c_j - c_1
    i = fit.index
    np.testing.assert_allclose(fit.cutpoints_path[i], cuts[i, 1:] - cuts[i, 0], atol=1e-6)
    ref = -(cuts[i, 0] + np.concatenate([[0.0], D[i]]))
    np.testing.assert_allclose(fit.effects, ref, atol=1e-6)


def test_behavior(workdir):
    df, rhs = _data(n=4000, seed=7, n_groups=30)
    fit = lasso_mlogit_stream(f"ym ~ {rhs} | g", df, penalty="cv_1se",
                                         unpenalized="x1", workdir=workdir)
    assert {f"{lv}:x1" for lv in (0, 1, 2)} <= set(fit.selected())
    assert abs(sum(fit.coef()[f"{lv}:x1"] for lv in (0, 1, 2))) < 1e-12   # centered
    pred = fit.predict().collect()
    probs = pred.select(pl.sum_horizontal(pl.col("^probability_.*$"))).to_series()
    assert np.allclose(probs, 1.0) and pred.height == len(df)
    assert "deviance" in fit.summary_text() and fit.summary_dict()["model"] == "multinomial"
    assert "CV deviance" in etable(fit, type="md")
    plain = lasso_mlogit_stream(f"ym ~ {rhs}", df, penalty="bic",
                                           workdir=workdir)
    assert list(plain.coef())[:3] == ["0:Intercept", "1:Intercept", "2:Intercept"]
    pp = plain.predict().collect()
    assert np.allclose(pp.select(pl.sum_horizontal(pl.col("^probability_.*$"))).to_series(), 1)
    ordered = lasso_oprobit_stream(f"yo ~ {rhs} | g", df, penalty=0.01,
                                          workdir=workdir)
    assert ordered.penalty == 0.01 and ordered.penalty_rule == "given"
    po = ordered.predict().collect()
    assert np.allclose(po.select(pl.sum_horizontal(pl.col("^probability_.*$"))).to_series(), 1)
    assert ordered.fixef()["effect"].len() == 30
    assert list(ordered.coef())[-2:] == ["cut2", "cut3"]


def test_errors(workdir):
    df, rhs = _data(n=500, seed=8, n_groups=5)
    with pytest.raises(ValueError, match="cannot be made of the fixed effect"):
        lasso_mlogit_stream(f"ym ~ {rhs} | g", df, fold_by="g", workdir=workdir)
    with pytest.raises(ValueError, match="at most one fixed effect"):
        lasso_ologit_stream(f"yo ~ {rhs} | g + x1", df, workdir=workdir)
    with pytest.raises(TypeError, match="grouped"):
        lasso_ologit_stream(f"yo ~ {rhs}", df, grouped=True, workdir=workdir)
    with pytest.raises(ValueError, match="plug-in penalty"):
        lasso_ologit_stream(f"yo ~ {rhs}", df, penalty="rigorous", workdir=workdir)


def _held_out_deviance(fit, df, rows):
    """-2 sum loglik / sum w of `rows` (the chosen penalty), by `predict`."""
    pred = fit.predict(df[rows]).collect()
    y = df[rows][fit.depvar].to_numpy()
    P = pred.select([f"probability_{lv}" for lv in fit.levels]).to_numpy()
    ok = ~np.isnan(P).any(axis=1)
    return -2.0 * np.log(P[ok, y[ok]]).sum() / ok.sum()


@pytest.mark.parametrize("fn,y", [(lasso_mlogit_stream, "ym"),
                                  (lasso_ologit_stream, "yo")])
def test_one_pass_cv_equals_separate_fits(fn, y, workdir):
    """Each fold's held-out deviance from the shared pass equals that of a
    separate fit on the fold's training rows, at the same penalty (with a
    fixed effect, whose groups a fold's model may leave out)."""
    df, rhs = _data(n=1500, seed=9, n_groups=40)
    fit = fn(f"{y} ~ {rhs} | g", df, workdir=workdir, n_lambdas=20, **TIGHT)
    fold = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    for li in (5, 12):
        for f in (0, 3):
            train = df.filter(pl.Series(fold != f))
            one = fn(f"{y} ~ {rhs} | g", train, penalty=float(fit.lambdas[li]),
                     workdir=workdir, **TIGHT)
            held = np.flatnonzero(fold == f)
            keep = np.isin(df["g"].to_numpy()[held], one.fe_levels["g"].to_numpy())
            dev = _held_out_deviance(one, df, held[keep])
            assert fit.cv_folds[f, li] == pytest.approx(dev, rel=1e-6)


def test_multinomial_group_without_a_level(workdir):
    """A group whose rows never have a level gets an effect of -inf there,
    and probability zero; cross-validation leaves it out of a fold's model
    only when the held-out rows have the level."""
    df, rhs = _data(n=3000, seed=10, n_groups=20)
    df = df.with_columns(pl.when((pl.col("g") == 3) & (pl.col("ym") == 2)).then(0)
                         .otherwise(pl.col("ym")).alias("ym"))
    fit = lasso_mlogit_stream(f"ym ~ {rhs} | g", df, workdir=workdir)
    row = fit.fixef().filter(pl.col("g") == 3)
    assert row["effect_2"].item() == -np.inf and np.isfinite(row["effect_0"].item())
    pred = fit.predict().filter(pl.col("g") == 3).collect()
    assert (pred["probability_2"] == 0.0).all()
    assert np.isfinite(fit.cv_mean).all()


def test_labels_and_level_order(workdir):
    df, rhs = _data(n=2000, seed=11)
    names = np.array(["low", "mid", "high", "top"], dtype=object)
    df = df.with_columns(pl.Series("yo", names[df["yo"].to_numpy()]),
                         pl.Series("ym", np.array(["a", "b", "c"], dtype=object)[
                             df["ym"].to_numpy()]))
    o = lasso_ologit_stream(f"yo ~ {rhs}", df, levels=["low", "mid", "high", "top"],
                                   penalty="bic", workdir=workdir)
    assert o.levels == ["low", "mid", "high", "top"] and o.coef()["x0"] > 0
    e = lasso_ologit_stream(f"yo ~ {rhs}", df.with_columns(
        pl.col("yo").cast(pl.Enum(["low", "mid", "high", "top"]))), penalty="bic",
        workdir=workdir)
    assert e.levels == o.levels
    np.testing.assert_allclose(e.coef_path, o.coef_path)
    m = lasso_mlogit_stream(f"ym ~ {rhs}", df, levels=["c", "a", "b"],
                                       penalty="bic", workdir=workdir, **TIGHT)
    assert m.coefnames[0] == "c:x0"
    m2 = lasso_mlogit_stream(f"ym ~ {rhs}", df, penalty="bic", workdir=workdir,
                                        **TIGHT)
    # the symmetric form does not depend on which level comes first
    c1, c2 = m.coef(), m2.coef()
    assert max(abs(c1[t] - c2[t]) for t in c2) < 1e-6


def test_auto_solver(workdir, monkeypatch):
    import penalized_stream._inmemory as im
    df, rhs = _data(n=500, seed=21)
    kw = dict(penalty="aic", n_lambdas=5, workdir=workdir)
    assert lasso_mlogit_stream(f"ym ~ {rhs}", df, **kw).diagnostics["solver"] == "in_memory"
    # a model's per-row state larger than the cache: streamed
    monkeypatch.setattr(im, "last_level_cache_bytes", lambda: 1024)
    assert lasso_mlogit_stream(f"ym ~ {rhs}", df, **kw).diagnostics["solver"] == "streaming"
    # a large cache does not lift the cap on the state
    monkeypatch.setattr(im, "last_level_cache_bytes", lambda: 2 ** 30)
    monkeypatch.setattr(im, "MAX_STATE_BYTES", 1024)
    assert lasso_mlogit_stream(f"ym ~ {rhs}", df, **kw).diagnostics["solver"] == "streaming"
    assert lasso_ologit_stream(f"yo ~ {rhs}", df, **kw).diagnostics["solver"] == "streaming"
    with pytest.raises(ValueError, match="multinomial"):
        lasso_ologit_stream(f"yo ~ {rhs}", df, solver="in_memory", **kw)


def test_profiled_information_made_psd():
    """With a fixed effect, rounding can leave the profiled information a
    slightly negative eigenvalue; the step's matrix is then clipped to
    positive semidefinite, and a matrix that is already is unchanged."""
    from penalized_stream._categorical import _psd
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    C = A @ A.T
    assert _psd(C) is C
    w, V = np.linalg.eigh(C)
    w[0] = -1e-4 * w[-1]
    bad = (V * w) @ V.T
    fixed = _psd(bad)
    assert np.linalg.eigvalsh(fixed).min() > -1e-10 * w[-1]
    np.testing.assert_allclose(fixed, (V * np.maximum(w, 0)) @ V.T, atol=1e-12)
