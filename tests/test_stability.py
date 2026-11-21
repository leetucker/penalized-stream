"""Stability selection against stabs (glmnet.lasso, complementary pairs)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from penalized_stream import stability_selection_stream
from penalized_stream._folds import fold_of
from penalized_stream.stability import parameters

from .conftest import simulate_panel


def _stabs(run_r, workdir, X, y, folds, q, cutoff, assumption):
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    np.savetxt(workdir / "folds.csv", folds, delimiter=",", fmt="%d")
    run_r(f"""
setwd("{workdir}")
suppressMessages({{library(stabs); library(glmnet)}})
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
folds <- as.matrix(read.csv("folds.csv", header = FALSE))
s <- stabsel(X, y, fitfun = glmnet.lasso, q = {q}, cutoff = {cutoff}, folds = folds,
             B = ncol(folds), sampling.type = "SS", assumption = "{assumption}",
             papply = lapply, verbose = FALSE)
write.csv(data.frame(max = s$max), "max.csv", row.names = FALSE)
cat(s$PFER, file = "pfer.txt")
""", workdir)
    probs = np.loadtxt(workdir / "max.csv", delimiter=",", skiprows=1)
    return probs, float(open(workdir / "pfer.txt").read())


@pytest.mark.parametrize("assumption", ["unimodal", "none"])
def test_matches_stabs(run_r, workdir, assumption):
    df, rhs = simulate_panel(n=3000, k=12, seed=31)
    fit = stability_selection_stream(f"y ~ {rhs}", df, q=4, pfer=None, cutoff=0.75,
                                     assumption=assumption, n_pairs=20, tol=1e-20,
                                     workdir=workdir, verbose=False)
    shards = fold_of(np.arange(len(df), dtype=np.uint64), 20, 0)
    folds = np.column_stack([np.isin(shards, h) for h in fit.subsamples[0::2]]).astype(int)
    X = df.select(fit.candidates).to_numpy()
    probs, pfer = _stabs(run_r, workdir, X, df["y"].to_numpy(), folds, 4, 0.75, assumption)
    np.testing.assert_allclose([fit.probabilities[c] for c in fit.candidates], probs)
    assert fit.pfer == pytest.approx(pfer, rel=5e-3)        # stabs rounds to 3 digits


def test_parameters_match_stabs_formulas():
    # the bound without assumptions: q^2 / ((2 cutoff - 1) p)
    q, b = parameters(100, 0.8, None, 2.0, 50, "none")
    assert q == int(np.floor(np.sqrt(2.0 * 0.6 * 100))) and b == pytest.approx(q * q / 100 / 0.6)
    q, b = parameters(100, 0.75, 5, None, 50, "unimodal")
    assert q == 5 and b == pytest.approx(25 / 100 / (2 * (0.5 - 1 / 100)))
    with pytest.raises(ValueError, match="one of q or pfer"):
        parameters(10, 0.8, 3, 1.0, 50, "none")
    with pytest.raises(ValueError, match="cutoff"):
        parameters(10, 0.4, 3, None, 50, "none")


def test_finds_the_signal_with_groups_and_fixed_effects(workdir):
    df, rhs = simulate_panel(n=4000, k=12, seed=32)
    df = df.with_columns((pl.col("h") % 4).cast(pl.Utf8).alias("region"))
    fit = stability_selection_stream(f"y ~ {rhs} + C(region) | g", df, groups="factors",
                                     unpenalized=["x11"], workdir=workdir, verbose=False)
    assert {"x0", "x3"} <= set(fit.selected)          # the two largest effects
    assert "x11" not in fit.candidates and "x11" in fit.selected_covariates()
    assert "C(region)" in fit.candidates and fit.n_subsamples == 100
    assert fit.path.shape[1] == len(fit.candidates)
    assert "stability selection" in fit.summary_text()
    assert fit.tidy()["probability"].is_sorted(descending=True)
