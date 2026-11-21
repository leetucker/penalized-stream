"""Double ML (partially linear) against DoubleML, and its behavior."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from penalized_stream import double_ml_stream
from penalized_stream._folds import fold_of


def _plr(n=2000, k=20, seed=0, theta=0.5, two=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 2, k)
    d = 0.8 * X[:, 0] - 0.5 * X[:, 3] + 0.3 * X[:, 7] + rng.standard_normal(n)
    d2 = 0.4 * X[:, 1] + 0.3 * d + rng.standard_normal(n)
    y = (theta * d + (0.3 * d2 if two else 0.0) + X[:, 0] + 0.6 * X[:, 3] - 0.4 * X[:, 11]
         + (1 + 0.4 * np.abs(X[:, 2])) * rng.standard_normal(n))
    cl = rng.integers(0, 80, n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)}
                      | {"y": y, "d": d, "d2": d2, "cl": cl})
    return df, " + ".join(f"x{j}" for j in range(k))


def _doubleml(df, d_cols, k, alpha, folds, K):
    import doubleml as dml
    from sklearn.linear_model import Lasso
    data = dml.DoubleMLData(df.to_pandas(), y_col="y", d_cols=d_cols,
                            x_cols=[f"x{j}" for j in range(k)])
    lasso = Lasso(alpha=alpha, tol=1e-14, max_iter=1_000_000)
    plr = dml.DoubleMLPLR(data, ml_l=lasso, ml_m=lasso, n_folds=K,
                          score="partialling out", draw_sample_splitting=False)
    idx = np.arange(len(df))
    plr.set_sample_splitting([[(idx[folds != f], idx[folds == f]) for f in range(K)]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plr.fit()
    return np.asarray(plr.coef), np.asarray(plr.se)


@pytest.mark.parametrize("two", [False, True])
def test_matches_doubleml(workdir, two):
    pytest.importorskip("doubleml")
    df, controls = _plr(seed=1, two=two)
    fml = "y ~ d + d2" if two else "y ~ d"
    fit = double_ml_stream(fml, df, controls=controls, penalty=0.05, standardize=False,
                           tol=1e-22, workdir=workdir, verbose=False)
    folds = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    coef, se = _doubleml(df, ["d", "d2"] if two else "d", 20, 0.05, folds, 5)
    np.testing.assert_allclose(fit.beta, coef, rtol=1e-7)
    np.testing.assert_allclose(fit.se, se, rtol=1e-6)


def test_estimates_the_effect(workdir):
    df, controls = _plr(n=20_000, seed=2)
    fit = double_ml_stream("y ~ d", df, controls=controls, workdir=workdir, verbose=False)
    lo, hi = fit.confint().select(pl.exclude(pl.String)).row(0)
    assert lo < 0.5 < hi and hi - lo < 0.1
    assert fit.penalty == "cv" and len(fit.nuisance) == 5


def test_clusters_repeats_and_rigorous(workdir):
    df, controls = _plr(seed=3)
    fit = double_ml_stream("y ~ d", df, controls=controls, vcov={"CRV1": "cl"},
                           n_repeats=3, workdir=workdir, verbose=False)
    assert fit.vcov_type == "CRV1:cl" and fit.n_clusters == {"cl": 80}
    assert fit.diagnostics["fold_by"] == "cl"        # whole clusters in each fold
    assert fit.theta_repeats.shape == (3, 1)
    assert fit.beta[0] == pytest.approx(np.median(fit.theta_repeats[:, 0]))
    rig = double_ml_stream("y ~ d", df, controls=controls, penalty="rigorous",
                           workdir=workdir, verbose=False)
    assert abs(rig.beta[0] - 0.5) < 0.15
    assert "double machine learning" in rig.summary_text()


def test_errors(workdir):
    df, controls = _plr(seed=4)
    with pytest.raises(ValueError, match="both treatments and controls"):
        double_ml_stream("y ~ d", df, controls="d + x1", workdir=workdir, verbose=False)
    with pytest.raises(ValueError, match="one-way"):
        double_ml_stream("y ~ d", df, controls=controls, vcov={"CRV1": "cl+x1"},
                         workdir=workdir, verbose=False)
