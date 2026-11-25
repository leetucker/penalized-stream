"""The sup-score test: its statistic against a direct computation (iid,
heteroskedastic, clustered, weighted, with a fixed effect), the exact
confidence set of the bound, the bootstrap against the multiplier bootstrap
done row by row, and its validity with irrelevant instruments."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from penalized_stream import SupScoreTest, double_selection_iv_stream

from .conftest import demean
from .test_double_selection_iv import _iv_data


def _residuals(df, fit, fe=None, weights=None):
    """The outcome's and the treatment's residuals on their selected controls
    and the instruments, the fixed effect (or the mean) partialled out."""
    ds = fit.double_selection
    cols = ["y", "d", *ds.instruments, *ds.controls]
    w = np.ones(len(df)) if weights is None else df[weights].to_numpy()
    if fe is not None:
        V = demean(df, cols, [fe], weights)
    else:
        V = df.select(cols).to_numpy()
        V = V - (w @ V) / w.sum()
    pos = {c: i for i, c in enumerate(cols)}
    sw = np.sqrt(w)[:, None]

    def resid(v, names):
        if not names:
            return v
        X = V[:, [pos[c] for c in names]]
        b = np.linalg.lstsq(X * sw, v * sw[:, 0], rcond=None)[0]
        return v - X @ b

    ry = resid(V[:, 0], ds.selected["y"])
    rd = resid(V[:, 1], ds.selected["d"])
    Z = V[:, [pos[c] for c in ds.instruments]]
    return ry, rd, Z, w


def _statistic(ry, rd, Z, w, a, variance, groups=None):
    e = ry - a * rd
    s = Z * (w * e)[:, None]
    if variance == "iid":
        v = (Z * Z).T @ w * (w @ (e * e)) / w.sum()
    elif variance == "hetero":
        v = (Z * Z * (w * e * e)[:, None]).sum(0)
    else:
        codes = np.unique(groups, return_inverse=True)[1]
        K = np.zeros((codes.max() + 1, Z.shape[1]))
        np.add.at(K, codes, s)
        v = (K * K).sum(0)
    return float(np.max(np.abs(s.sum(0)) / np.sqrt(v)))


@pytest.mark.parametrize("vcov,fe,weights", [
    ("hetero", None, None), ("iid", None, None), ({"CRV1": "g"}, "g", None),
    ("hetero", "g", "w"), ({"CRV1": "g"}, None, "w")])
def test_statistic_and_bound_set_match_a_direct_computation(workdir, vcov, fe, weights):
    df, controls, zs = _iv_data(n=2500, seed=11, n_groups=30)
    df = df.with_columns(w=pl.Series(np.random.default_rng(3).uniform(0.5, 2.0, len(df))))
    fe_part = " | g" if fe else ""
    fit = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]{fe_part}", df, controls=controls,
                                     vcov=vcov, weights=weights, sup_score=True,
                                     workdir=workdir, verbose=False)
    test = fit.double_selection.sup_score
    assert isinstance(test, SupScoreTest)
    variance = vcov if isinstance(vcov, str) else "cluster"
    assert test.variance == variance and test.method == "bound"
    ry, rd, Z, w = _residuals(df, fit, fe, weights)
    g = df["g"].to_numpy()
    for a, s in zip(test.grid["value"][::10], test.grid["statistic"][::10], strict=True):
        assert s == pytest.approx(_statistic(ry, rd, Z, w, a, variance, g), rel=1e-8)
    assert test.statistic == pytest.approx(_statistic(ry, rd, Z, w, 0.0, variance, g),
                                           rel=1e-8)
    k = 1.1 * norm.ppf(1 - 0.05 / (2 * 3))
    assert test.critical_value == pytest.approx(k)
    assert test.rejected and test.p_value < 0.01
    # one bounded interval around the effect (0.5), whose ends are where the
    # statistic crosses the critical value
    assert len(test.confidence_set) == 1
    lo, hi = test.confidence_set[0]
    assert lo < 0.5 < hi
    for end, step in ((lo, -1), (hi, 1)):
        assert _statistic(ry, rd, Z, w, end, variance, g) == pytest.approx(k, rel=1e-7)
        assert _statistic(ry, rd, Z, w, end - step * 1e-4, variance, g) < k
        assert _statistic(ry, rd, Z, w, end + step * 1e-4, variance, g) > k
    inside = (test.grid["value"] >= lo) & (test.grid["value"] <= hi)
    assert (~test.grid["rejected"] == inside).all()
    assert "confidence set: [" in fit.double_selection.summary_text()


@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "g"}])
def test_bootstrap_matches_the_multiplier_bootstrap(workdir, vcov):
    df, controls, zs = _iv_data(n=2500, m=6, seed=12, n_groups=60)
    fe_part = " | g"
    base = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]{fe_part}", df, controls=controls,
                                      vcov=vcov, workdir=workdir, verbose=False)
    null = base.coef()["d"] + 2.0 * float(base.se[base.coefnames.index("d")])
    fit = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]{fe_part}", df, controls=controls,
                                     vcov=vcov, sup_score=True,
                                     sup_score_options={"method": "bootstrap", "null": null,
                                                        "draws": 4000, "seed": 1},
                                     workdir=workdir, verbose=False)
    test = fit.double_selection.sup_score
    variance = "hetero" if vcov == "hetero" else "cluster"
    ry, rd, Z, w = _residuals(df, fit, "g")
    g = df["g"].to_numpy()
    stat = _statistic(ry, rd, Z, w, null, variance, g)
    assert test.statistic == pytest.approx(stat, rel=1e-8)
    # the multiplier bootstrap row by row: Gaussian multipliers on each row's
    # (or each cluster's) scores, each draw scaled by the observed deviations
    e = ry - null * rd
    s = Z * (w * e)[:, None]
    if variance == "cluster":
        codes = np.unique(g, return_inverse=True)[1]
        K = np.zeros((codes.max() + 1, Z.shape[1]))
        np.add.at(K, codes, s)
        s = K
    sd = np.sqrt((s * s).sum(0))
    xi = np.random.default_rng(7).standard_normal((4000, s.shape[0]))
    sims = np.abs(xi @ s / sd).max(axis=1)
    p_rows = float(np.mean(sims > stat))
    assert 0.01 < p_rows < 0.6
    assert test.p_value == pytest.approx(p_rows, abs=0.035)
    assert test.critical_value != test.critical_value      # nan: no bound
    lo, hi = test.confidence_set[0]
    assert len(test.confidence_set) == 1 and lo < base.coef()["d"] < hi
    assert test.at_grid_edge == (False, False)


def test_valid_with_irrelevant_instruments(workdir):
    df, controls, zs = _iv_data(n=3000, seed=13)
    rng = np.random.default_rng(13)
    df = df.with_columns([pl.Series(f"z{j}", rng.standard_normal(len(df))) for j in range(3)])
    fit = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]", df, controls=controls,
                                     sup_score=True, sup_score_options={"null": 0.5},
                                     workdir=workdir, verbose=False)
    test = fit.double_selection.sup_score
    assert not test.rejected and test.p_value > 0.05
    # the instruments say nothing about the effect: the set is unbounded
    ends = [v for iv in test.confidence_set for v in iv]
    assert np.isinf(ends).any()
    assert any(lo <= 0.5 <= hi for lo, hi in test.confidence_set)
    boot = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]", df, controls=controls,
                                      sup_score=True,
                                      sup_score_options={"method": "bootstrap", "null": 0.5,
                                                         "grid": (-5.0, 5.0, 41)},
                                      workdir=workdir, verbose=False)
    bt = boot.double_selection.sup_score
    assert not bt.rejected and bt.at_grid_edge != (False, False)
    assert "reaches the grid's edge" in bt.summary_text()


def test_select_instruments_and_partialling_out(workdir):
    df, controls, zs = _iv_data(n=2500, m=30, seed=14)
    fit = double_selection_iv_stream(f"y ~ 1 + [d ~ {zs}]", df, controls=controls,
                                     select_instruments=True, method="partialling_out",
                                     sup_score=True, workdir=workdir, verbose=False)
    test = fit.double_selection.sup_score
    assert test.n_instruments == 30                  # every instrument, not the selected
    assert test.critical_value == pytest.approx(1.1 * norm.ppf(1 - 0.05 / 60))
    assert "d" not in fit.double_selection.selected  # as without the test
    lo, hi = test.confidence_set[0]
    assert lo < 0.5 < hi


def test_options(workdir):
    df, controls, zs = _iv_data(n=500, seed=15)
    fml = f"y ~ 1 + [d ~ {zs}]"
    plain = double_selection_iv_stream(fml, df, controls=controls, workdir=workdir,
                                       verbose=False)
    assert plain.double_selection.sup_score is None
    for opts, match in (({"methods": "bound"}, "unknown"), ({"method": "ar"}, "method"),
                        ({"level": 1.5}, "level"), ({"c": 0}, "c must"),
                        ({"draws": 0}, "draws"), ({"grid": (1.0, 0.0, 5)}, "grid"),
                        ({"grid": [np.nan]}, "grid")):
        with pytest.raises(ValueError, match=match):
            double_selection_iv_stream(fml, df, controls=controls, sup_score=True,
                                       sup_score_options=opts, workdir=workdir)
    with pytest.raises(ValueError, match="sup_score=True"):
        double_selection_iv_stream(fml, df, controls=controls,
                                   sup_score_options={"null": 1.0}, workdir=workdir)
    fit = double_selection_iv_stream(fml, df, controls=controls, sup_score=True,
                                     sup_score_options={"grid": [0.0, 0.5, 1.0],
                                                        "level": 0.9, "c": 1.0},
                                     workdir=workdir, verbose=False)
    test = fit.double_selection.sup_score
    assert test.grid["value"].to_list() == [0.0, 0.5, 1.0]
    assert test.critical_value == pytest.approx(norm.ppf(1 - 0.1 / 6))
