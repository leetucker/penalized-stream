"""Post-double-selection with instruments: the selections against hdm's
rlassoIVselectX and rlassoIV, and the 2SLS on the union against fixest."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import double_selection_iv_stream, double_selection_stream

from .conftest import BRACKETED_IV, demean


def _iv_data(n=3000, k=40, m=3, seed=0, n_groups=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 1, k)
    Z = rng.standard_normal((n, m)) + 0.3 * X[:, [0]] - 0.2 * X[:, [5]]
    u = rng.standard_normal(n)
    pi = np.zeros(m)
    pi[:3] = [0.8, -0.6, 0.5]
    d = Z @ pi + 0.6 * X[:, 0] - 0.4 * X[:, 4] + 0.7 * u + rng.standard_normal(n)
    y = (0.5 * d + 0.8 * X[:, 0] + 0.5 * X[:, 8] - 0.3 * X[:, 12] + u
         + (0.6 + 0.3 * np.abs(X[:, 2])) * rng.standard_normal(n))
    cols = {f"x{j}": X[:, j] for j in range(k)} | {f"z{j}": Z[:, j] for j in range(m)}
    if n_groups:
        g = rng.integers(0, n_groups, n)
        y = y + rng.normal(0, 0.5, n_groups)[g]
        d = d + rng.normal(0, 0.5, n_groups)[g]
        cols["g"] = g
    df = pl.DataFrame(cols | {"y": y, "d": d})
    return (df, " + ".join(f"x{j}" for j in range(k)), " + ".join(f"z{j}" for j in range(m)))


def _save(workdir, df, k, m, fe=None):
    xs = [f"x{j}" for j in range(k)]
    zs = [f"z{j}" for j in range(m)]
    if fe is None:
        X, Z, y, d = (df.select(xs).to_numpy(), df.select(zs).to_numpy(),
                      df["y"].to_numpy(), df["d"].to_numpy())
    else:   # hdm on the data with the fixed effect partialled out by hand
        V = demean(df, ["y", "d", *zs, *xs], [fe])
        y, d, Z, X = V[:, 0], V[:, 1], V[:, 2:2 + m], V[:, 2 + m:]
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "Z.csv", Z, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "d.csv", d)
    df.write_csv(workdir / "df.csv")


_READ = """
suppressMessages({{library(hdm); library(fixest)}})
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); colnames(X) <- paste0("x", 0:{k1})
Z <- as.matrix(read.csv("Z.csv", header = FALSE)); colnames(Z) <- paste0("z", 0:{m1})
y <- scan("y.csv", quiet = TRUE); d <- scan("d.csv", quiet = TRUE)
df <- read.csv("df.csv")
sel <- function(ix) writeLines(names(ix)[ix], paste0("sel_", deparse(substitute(ix)), ".txt"))
tsls <- function(U, Zu, fe) {{
  f <- paste("y ~", paste(c("1", U), collapse = " + "), if (fe) "| g" else "",
             "| d ~", paste(Zu, collapse = " + "))
  r <- feols(as.formula(f), df, vcov = "hetero")
  write.csv(data.frame(est = coef(r)[["fit_d"]], se = se(r)[["fit_d"]]), "est.csv",
            row.names = FALSE)
}}
"""


def _read(workdir, name):
    return [s for s in (workdir / f"sel_{name}.txt").read_text().split() if s]


def _check_hdm(fit, workdir):
    """The partialling-out estimate against hdm's: the coefficient exactly,
    the SE up to the small-sample factors, with K = 2 (the intercept and d):
    hdm's homoscedastic SE divides by N - 1 where hdfe-stream's divides by
    N - K, and hdm's robust SE is HC0 where hdfe-stream's has N / (N - K)."""
    ref = np.genfromtxt(workdir / "hdm.csv", delimiter=",", names=True)
    assert fit.coef()["d"] == pytest.approx(float(ref["est"]), rel=1e-8)
    n = fit.n_obs
    se = float(fit.se[fit.coefnames.index("d")])
    factor = n / (n - 2) if fit.vcov_type == "hetero" else (n - 1) / (n - 2)
    assert se == pytest.approx(float(ref["se"]) * np.sqrt(factor), rel=1e-8)


def _check_final(fit, workdir):
    ref = np.genfromtxt(workdir / "est.csv", delimiter=",", names=True)
    assert fit.coef()["d"] == pytest.approx(float(ref["est"]), rel=1e-8)
    se = float(fit.se[fit.coefnames.index("d")])
    assert se == pytest.approx(float(ref["se"]), rel=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_few_instruments_match_hdm_select_x(run_r, workdir, seed):
    df, controls, zs = _iv_data(seed=seed)
    fit = double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                     workdir=workdir, verbose=False)
    _save(workdir, df, 40, 3)
    run_r(_READ.format(workdir=workdir, k1=39, m1=2) + """
r <- rlassoIVselectX(X, d, y, Z)
S <- r$selection.matrix
I_y <- S[, "y"]; I_d <- S[, "d1"]; I_z0 <- S[, "z0"]; I_z1 <- S[, "z1"]; I_z2 <- S[, "z2"]
sel(I_y); sel(I_d); sel(I_z0); sel(I_z1); sel(I_z2)
U <- colnames(X)[I_y | I_d | I_z0 | I_z1 | I_z2]
tsls(U, colnames(Z), FALSE)
write.csv(data.frame(est = r$coefficients[[1]], se = r$se[[1]]), "hdm.csv", row.names = FALSE)
""", workdir)
    po = double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                    method="partialling_out", vcov="iid",
                                    workdir=workdir, verbose=False)
    _check_hdm(po, workdir)
    assert po.double_selection.selected == fit.double_selection.selected
    assert po.coefnames == ["Intercept", "d"]
    ds = fit.double_selection
    assert ds.selected["y"] == _read(workdir, "I_y")
    assert ds.selected["d"] == _read(workdir, "I_d")
    for j in range(3):
        assert ds.selected[f"z{j}"] == _read(workdir, f"I_z{j}")
    assert ds.instruments_used == ["z0", "z1", "z2"]
    _check_final(fit, workdir)
    assert fit.is_iv and fit.f_stat_1st_stage[0] > 100


def test_many_instruments_match_hdm_rlasso_iv(run_r, workdir):
    df, controls, zs = _iv_data(m=50, seed=2)
    fit = double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                     select_instruments=True, workdir=workdir,
                                     verbose=False)
    _save(workdir, df, 40, 50)
    run_r(_READ.format(workdir=workdir, k1=39, m1=49) + """
ZX <- cbind(Z, X)
fs <- rlasso(ZX, d)
I_fs <- fs$index
PZ <- as.matrix(predict(fs))
I_fit <- rlasso(X, PZ)$index
I_y <- rlasso(X, y)$index; I_d <- rlasso(X, d)$index
sel(I_fs); sel(I_fit); sel(I_y); sel(I_d)
# the same selections as rlassoIV's
r <- rlassoIV(X, d, y, Z, select.Z = TRUE, select.X = TRUE)
stopifnot(all(r$selection.matrixZ[, 1] == I_fs), all(r$selection.matrix[, 1] == I_y),
          all(r$selection.matrix[, 2] == I_fit))
used <- intersect(colnames(Z), names(I_fs)[I_fs])
xfs <- intersect(colnames(X), names(I_fs)[I_fs])
U <- colnames(X)[I_y | I_d | I_fit | colnames(X) %in% xfs]
tsls(U, used, FALSE)
write.csv(data.frame(est = r$coefficients[[1]], se = r$se[[1]]), "hdm.csv", row.names = FALSE)
""", workdir)
    po = double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                    select_instruments=True, method="partialling_out",
                                    workdir=workdir, verbose=False)
    _check_hdm(po, workdir)
    assert "d" not in po.double_selection.selected   # hdm's estimate does not use it
    assert "estimate: partialling-out" in po.double_selection.summary_text()
    ds = fit.double_selection
    fs = _read(workdir, "I_fs")
    assert ds.instruments_used == [s for s in fs if s.startswith("z")]
    assert ds.selected["d (first stage)"] == [s for s in fs if s.startswith("x")]
    assert ds.selected["d (first-stage fit)"] == _read(workdir, "I_fit")
    assert ds.selected["y"] == _read(workdir, "I_y")
    assert ds.selected["d"] == _read(workdir, "I_d")
    _check_final(fit, workdir)


def test_fixed_effect_matches_hdm_on_demeaned_data(run_r, workdir):
    df, controls, zs = _iv_data(n=4000, seed=3, n_groups=60)
    fit = double_selection_iv_stream(f"y ~ 1 | g | d ~ {zs}", df, controls=controls,
                                     workdir=workdir, verbose=False)
    _save(workdir, df, 40, 3, fe="g")
    run_r(_READ.format(workdir=workdir, k1=39, m1=2) + """
r <- rlassoIVselectX(X, d, y, Z)
S <- r$selection.matrix
U <- colnames(X)[apply(S, 1, any)]
writeLines(U, "sel_U.txt")
tsls(U, colnames(Z), TRUE)
write.csv(data.frame(est = r$coefficients[[1]], se = r$se[[1]]), "hdm.csv", row.names = FALSE)
""", workdir)
    assert fit.double_selection.union == _read(workdir, "U")
    _check_final(fit, workdir)
    po = double_selection_iv_stream(f"y ~ 1 | g | d ~ {zs}", df, controls=controls,
                                    method="partialling_out", workdir=workdir,
                                    verbose=False)
    ref = np.genfromtxt(workdir / "hdm.csv", delimiter=",", names=True)
    assert po.coef()["d"] == pytest.approx(float(ref["est"]), rel=1e-8)
    assert po.coefnames == ["d"]


def test_bracketed_syntax(workdir):
    """pyfixest 0.70's `y ~ x + [d ~ z] | fe` is the same model as `y ~ x | fe | d ~ z`."""
    if not BRACKETED_IV:
        pytest.skip("the bracketed IV syntax needs pyfixest 0.70 or later")
    df, controls, zs = _iv_data(n=3000, seed=4)
    df = df.with_columns(g=pl.Series(np.arange(len(df)) % 7))
    fits = [double_selection_iv_stream(fml, df, controls=controls, penalty="bic",
                                       workdir=workdir, verbose=False)
            for fml in (f"y ~ 1 + [d ~ {zs}] | g", f"y ~ 1 | g | d ~ {zs}")]
    assert fits[0].double_selection.union == fits[1].double_selection.union
    a, b = (fit.coef() for fit in fits)
    assert list(a) == list(b)
    np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-12)


def test_groups(workdir):
    df, controls, zs = _iv_data(n=3000, seed=4)
    rng = np.random.default_rng(4)
    region = rng.integers(0, 6, len(df))
    shift = np.array([0.0, 0.8, -0.5, 0.3, 0.0, 0.6])[region]
    df = df.with_columns(region=pl.Series([f"r{v}" for v in region]),
                         y=pl.col("y") + shift, d=pl.col("d") + 0.7 * shift)
    rhs = controls + " + C(region)"
    for fit in (double_selection_stream("y ~ d", df, controls=rhs, groups="factors",
                                        penalty="cv", workdir=workdir, verbose=False),
                double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=rhs,
                                           groups="factors", penalty="bic",
                                           workdir=workdir, verbose=False)):
        levels = [c for c in fit.double_selection.controls if c.startswith("C(region)")]
        chosen = [c for c in fit.double_selection.union if c.startswith("C(region)")]
        assert chosen == levels           # the factor enters as a block
        assert all(c in fit.coefnames for c in levels)
    with pytest.raises(ValueError, match="rigorous"):
        double_selection_stream("y ~ d", df, controls=rhs, groups="factors",
                                workdir=workdir)
    with pytest.raises(ValueError, match="not a control"):
        double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                   groups={"a": ["z0", "x1"]}, penalty="bic",
                                   workdir=workdir)


def test_behavior_and_errors(workdir):
    df, controls, zs = _iv_data(n=3000, seed=5, n_groups=40)
    fit = double_selection_iv_stream(f"y ~ x3 | g | d ~ {zs}", df,
                                     controls=controls.replace("x3 + ", ""),
                                     unpenalized="x1", vcov={"CRV1": "g"},
                                     workdir=workdir, verbose=False)
    ds = fit.double_selection
    assert ds.exogenous == ["x3"] and ds.loadings_cluster == ["g"]
    assert "x1" in ds.union and {"x3", "x1", "d"} <= set(fit.coefnames)
    lo, hi = fit.confint().select(pl.exclude(pl.String)).row(fit.coefnames.index("d"))
    assert lo < 0.5 < hi
    assert "instruments: z0, z1, z2" in ds.summary_text()
    po = double_selection_iv_stream(f"y ~ x3 | g | d ~ {zs}", df,
                                    controls=controls.replace("x3 + ", ""), unpenalized="x1",
                                    vcov={"CRV1": "g"}, method="partialling_out",
                                    workdir=workdir, verbose=False)
    lo, hi = po.confint().select(pl.exclude(pl.String)).row(po.coefnames.index("d"))
    assert lo < 0.5 < hi
    assert abs(po.coef()["d"] - fit.coef()["d"]) < 0.05
    with pytest.raises(ValueError, match="method must be"):
        double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls,
                                   method="chs", workdir=workdir)
    with pytest.raises(ValueError, match="double_selection_stream"):
        double_selection_iv_stream("y ~ d", df, controls=controls, workdir=workdir)
    with pytest.raises(ValueError, match="both controls and instruments"):
        double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", df, controls=controls + " + z0",
                                   workdir=workdir)
    # instruments that are factors, and their interactions, as written (with
    # pyfixest 0.60, hdfe-stream 0.13.3 reads the `:` of `y ~ 1 | d ~ C(q):x0` as a
    # fixed-effect interaction, so this needs the bracketed syntax)
    if BRACKETED_IV:
        q = np.random.default_rng(6).integers(0, 4, len(df))
        fac = df.with_columns(q=pl.Series(q), d=pl.col("d") + 0.8 * pl.Series(q == 2) * 1.0)
        ff = double_selection_iv_stream("y ~ 1 + [d ~ C(q) + C(q):x0]", fac,
                                        controls=controls, workdir=workdir, verbose=False)
        assert ff.double_selection.instruments[:3] == ["C(q)[T.1]", "C(q)[T.2]",
                                                       "C(q)[T.3]"]
        assert ff.is_iv and "d" in ff.coefnames
    weak = df.with_columns([pl.Series(f"z{j}", np.random.default_rng(j).standard_normal(
        len(df))) for j in range(3)])
    with pytest.raises(ValueError, match="selected no instrument"):
        double_selection_iv_stream(f"y ~ 1 | d ~ {zs}", weak, controls=controls,
                                   select_instruments=True, workdir=workdir,
                                   verbose=False)
