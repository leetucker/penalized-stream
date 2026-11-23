"""Post-double-selection against hdm's rlassoEffect."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import double_selection_stream

from .conftest import demean


def _confounded(n=2000, k=50, seed=0):
    """Controls that drive both the treatment and the outcome."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 2, k)
    gd = np.zeros(k)
    gd[[0, 1, 2, 7]] = [0.8, -0.6, 0.5, 0.4]
    gy = np.zeros(k)
    gy[[0, 2, 9, 13]] = [1.0, 0.7, -0.5, 0.4]
    d = X @ gd + rng.standard_normal(n)
    y = 0.5 * d + X @ gy + (0.7 + 0.3 * np.abs(X[:, 3])) * rng.standard_normal(n)
    g = rng.integers(0, 80, n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)}
                      | {"y": y + 0.03 * g, "d": d + 0.02 * g, "g": g})
    return df, " + ".join(f"x{j}" for j in range(k))


def _rlasso_effect(run_r, workdir, X, y, d):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "d.csv", d)
    run_r(f"""
setwd("{workdir}")
suppressMessages(library(hdm))
X <- as.matrix(read.csv("X.csv", header = FALSE))
y <- scan("y.csv", quiet = TRUE); d <- scan("d.csv", quiet = TRUE)
fit <- rlassoEffect(X, y, d, method = "double selection")
write.csv(data.frame(alpha = fit$alpha, se = fit$se, s = sum(fit$selection.index)),
          "ds.csv", row.names = FALSE)
write.csv(data.frame(index = as.integer(fit$selection.index)), "index.csv",
          row.names = FALSE)
""", workdir)
    out = np.genfromtxt(workdir / "ds.csv", delimiter=",", names=True)
    index = np.genfromtxt(workdir / "index.csv", delimiter=",", skip_header=1).astype(bool)
    return float(out["alpha"]), float(out["se"]), int(out["s"]), index


@pytest.mark.parametrize("seed", [0, 1])
def test_matches_hdm_rlasso_effect(run_r, workdir, seed):
    df, controls = _confounded(seed=seed)
    fit = double_selection_stream("y ~ d", df, controls=controls, workdir=workdir,
                                  verbose=False)
    X = df.select([f"x{j}" for j in range(50)]).to_numpy()
    alpha, se, s, index = _rlasso_effect(run_r, workdir, X, df["y"].to_numpy(),
                                         df["d"].to_numpy())
    ds = fit.double_selection
    assert ds.union == [f"x{j}" for j in np.flatnonzero(index)]
    np.testing.assert_allclose(fit.coef()["d"], alpha, rtol=1e-10)
    # hdm scales the HC0 variance by n/(n - s - 1); HC1 by n/(n - s - 2)
    n = len(df)
    np.testing.assert_allclose(dict(zip(fit.coefnames, fit.se, strict=True))["d"] * np.sqrt((n - s - 2) / (n - s - 1)), se,
                               rtol=1e-8)


def test_fixed_effect_is_hdm_on_demeaned_data(run_r, workdir):
    df, controls = _confounded(seed=3)
    fit = double_selection_stream("y ~ d | g", df, controls=controls, fixef_rm="none",
                                  workdir=workdir, verbose=False)
    names = [f"x{j}" for j in range(50)]
    R = demean(df, ["y", "d", *names], ["g"])
    alpha, _, _, index = _rlasso_effect(run_r, workdir, R[:, 2:], R[:, 0], R[:, 1])
    assert fit.double_selection.union == [names[j] for j in np.flatnonzero(index)]
    np.testing.assert_allclose(fit.coef()["d"], alpha, rtol=1e-8)


def test_selection_report_and_always_included(workdir):
    df, controls = _confounded(seed=5)
    fit = double_selection_stream("y ~ d", df, controls=controls, unpenalized=["x40"],
                                  vcov={"CRV1": "g"}, workdir=workdir, verbose=False)
    ds = fit.double_selection
    assert "x40" in ds.union and "x40" not in ds.selected["y"]
    assert ds.loadings_cluster == ["g"]
    assert set(ds.selected) == {"y", "d"}
    assert "post-double-selection" in ds.summary_text()
    assert fit.vcov_type == "CRV1:g"


def test_cross_validated_penalty(workdir):
    df, controls = _confounded(seed=6)
    fit = double_selection_stream("y ~ d", df, controls=controls, penalty="cv",
                                  workdir=workdir, verbose=False)
    rig = double_selection_stream("y ~ d", df, controls=controls, workdir=workdir,
                                  verbose=False)
    assert len(fit.double_selection.union) >= len(rig.double_selection.union)


@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "g"}])
def test_loadings_read_in_batches(workdir, monkeypatch, vcov):
    """The plug-in loadings read the saved rows a batch at a time: with
    batches of 1,000 rows (9 of them, so the clustered sums are compacted
    across batches) the fit is the one from a single batch."""
    from penalized_stream import _subset

    df, controls = _confounded(n=9000, seed=3)
    one = double_selection_stream("y ~ d", df, controls=controls, vcov=vcov,
                                  workdir=workdir, verbose=False)
    monkeypatch.setattr(_subset, "BATCH_BYTES", 1)
    many = double_selection_stream("y ~ d", df, controls=controls, vcov=vcov,
                                   workdir=workdir, verbose=False)
    assert many.double_selection.selected == one.double_selection.selected
    np.testing.assert_allclose(many.coef()["d"], one.coef()["d"], rtol=1e-12)
    np.testing.assert_allclose(many.se, one.se, rtol=1e-12)
