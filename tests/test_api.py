"""The estimators' behavior: choices of penalty, results, prediction, sample,
input checks."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from penalized_stream import PenalizedResult, elastic_net_stream, lasso_stream, ridge_stream

from .conftest import simulate_panel


@pytest.fixture(scope="module")
def panel():
    return simulate_panel(seed=11)


def test_information_criteria_by_direct_computation(panel, workdir):
    df, rhs = panel
    fit = lasso_stream(f"y ~ {rhs}", df, penalty="bic", workdir=workdir, verbose=False)
    X = df.select(fit.coefnames).to_numpy()
    y = df["y"].to_numpy()
    n = len(df)
    for i in (5, 40, 90):
        e = y - fit.intercept_path[i] - X @ fit.coef_path[i]
        rss = e @ e
        df_i = (fit.coef_path[i] != 0).sum() + 1           # + the intercept
        np.testing.assert_allclose(fit.criteria["bic"][i],
                                   n * np.log(rss / n) + np.log(n) * df_i, rtol=1e-9)
        np.testing.assert_allclose(fit.criteria["aic"][i], n * np.log(rss / n) + 2 * df_i,
                                   rtol=1e-9)
    assert fit.index == int(np.argmin(fit.criteria["bic"])) and fit.penalty_rule == "bic"
    assert fit.cv_mean is None and fit.n_folds is None


def test_penalty_choices_and_paths(panel, workdir):
    df, rhs = panel
    fit = lasso_stream(f"y ~ {rhs}", df, tol=1e-20, workdir=workdir, verbose=False)
    assert fit.penalty_rule == "lambda_min" and fit.penalty == fit.lambda_min
    assert fit.lambda_1se >= fit.lambda_min
    assert len(fit.selected("lambda_1se")) <= len(fit.selected())
    one = lasso_stream(f"y ~ {rhs}", df, penalty="cv_1se", workdir=workdir, verbose=False)
    assert one.penalty == pytest.approx(fit.lambda_1se)
    given = lasso_stream(f"y ~ {rhs}", df, penalty=fit.lambda_min, tol=1e-20,
                         workdir=workdir, verbose=False)
    np.testing.assert_allclose(given.coef_path[-1], fit.coef_path[fit.index], atol=1e-6)
    assert given.penalty_rule == "given"
    cv = fit.cv()
    assert cv.columns[:5] == ["lambda", "n_nonzero", "df", "cv_mean", "cv_se"]
    assert fit.path().height == len(fit.lambdas) * len(fit.coefnames)
    assert fit.tidy()["term"][0] == "Intercept"


def test_predict_without_fixed_effects(panel, workdir):
    df, rhs = panel
    fit = lasso_stream(f"y ~ {rhs}", df, workdir=workdir, verbose=False)
    pred = fit.predict().collect()["xb"].to_numpy()
    X = df.select(fit.coefnames).to_numpy()
    np.testing.assert_allclose(pred, fit.intercept_path[fit.index]
                               + X @ fit.coef_path[fit.index], rtol=1e-10)
    new = fit.predict(df.head(10)).collect()
    assert new.height == 10 and "__ps_fold" not in new.columns


def test_sample_reports_dropped_rows(workdir):
    df, rhs = simulate_panel(seed=12)
    df = df.with_columns(pl.when(pl.int_range(pl.len()) % 50 == 3).then(None)
                         .otherwise(pl.col("x2")).alias("x2"))
    fit = lasso_stream(f"y ~ {rhs} | g", df, workdir=workdir, verbose=False)
    s = fit.sample().collect()
    assert s["in_sample"].sum() == fit.n_obs
    assert (s.filter(pl.col("x2").is_null())["dropped_because"] == "missing").all()
    assert "__ps_fold" not in s.columns


def test_categoricals_and_unpenalized_formula(workdir):
    df, rhs = simulate_panel(seed=13)
    df = df.with_columns((pl.col("h") % 4).cast(pl.Utf8).alias("region"))
    fit = lasso_stream(f"y ~ {rhs} + C(region)", df, unpenalized="x0 + i(h)",
                       workdir=workdir, verbose=False)
    assert any(n.startswith("C(region)") for n in fit.coefnames)
    hs = [n for n in fit.coefnames if n.startswith("h::")]
    assert hs and set(hs) <= set(fit.unpenalized) and "x0" in fit.unpenalized
    assert all(c in fit.selected() for c in fit.unpenalized)


def test_collinear_with_fixed_effects_is_dropped(workdir):
    df, rhs = simulate_panel(seed=14)
    df = df.with_columns((pl.col("g") * 0.5).alias("gx"))
    with pytest.warns(UserWarning, match="no variation left"):
        fit = lasso_stream(f"y ~ {rhs} + gx | g", df, workdir=workdir, verbose=False)
    assert fit.dropped == ["gx"] and fit.coef()["gx"] == 0.0


def test_elastic_net_and_ridge_results(panel, workdir):
    df, rhs = panel
    en = elastic_net_stream(f"y ~ {rhs} | g", df, l1_ratio=0.3, workdir=workdir,
                            verbose=False)
    assert en.method == "Elastic net" and en.l1_ratio == 0.3
    r = ridge_stream(f"y ~ {rhs} | g", df, penalty="aic", workdir=workdir, verbose=False)
    assert r.method == "Ridge" and len(r.selected()) == len(r.coefnames)
    assert (r.df[1:] >= r.df[:-1] - 1e-9).all()   # ridge df grows as the penalty falls


def test_reports(panel, workdir, capsys):
    df, rhs = panel
    fit = lasso_stream(f"y ~ {rhs} | g + h", df, workdir=workdir, verbose=False)
    fit.summary()
    out = capsys.readouterr().out
    assert out.startswith("### y ~") and "lambda_min" in out and "g: " in out
    d = json.loads(fit.summary_json())
    assert d["method"] == "Lasso" and d["fixed_effects"] == ["g", "h"]
    assert isinstance(fit, PenalizedResult) and "Lasso" in repr(fit)


def test_plots(panel, workdir):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    df, rhs = panel
    fit = lasso_stream(f"y ~ {rhs}", df, workdir=workdir, verbose=False)
    assert fit.plot_path() is not None and fit.plot_cv() is not None


@pytest.mark.parametrize("kwargs,match", [
    ({"l1_ratio": 1.5}, "l1_ratio"),
    ({"penalty": "best"}, "penalty must be"),
    ({"n_folds": 1}, "n_folds"),
    ({"cv_fixed_effects": "exact"}, "cv_fixed_effects"),
    ({"fold_by": "nope"}, "not found"),
    ({"unpenalized": ["zz"]}, "not covariates"),
])
def test_input_errors(panel, workdir, kwargs, match):
    df, rhs = panel
    fn = elastic_net_stream if "l1_ratio" in kwargs else lasso_stream
    with pytest.raises(ValueError, match=match):
        fn(f"y ~ {rhs}", df, workdir=workdir, verbose=False, **kwargs)


def test_formula_errors(panel, workdir):
    df, rhs = panel
    with pytest.raises(ValueError, match="instrumental"):
        lasso_stream("y ~ x1 + [x0 ~ x2] | g", df, workdir=workdir, verbose=False)
    with pytest.raises(ValueError, match="rigorous"):
        lasso_stream(f"y ~ {rhs}", df, cluster="g", workdir=workdir, verbose=False)
    with pytest.raises(TypeError, match="unknown options"):
        lasso_stream(f"y ~ {rhs}", df, workdir=workdir, verbose=False, nope=1)
