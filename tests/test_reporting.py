"""etable: the table of penalized fits."""

from __future__ import annotations

import pytest

from penalized_stream import double_selection_stream, elastic_net_stream, etable, lasso_stream

from .conftest import simulate_panel


@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    df, rhs = simulate_panel(seed=21)
    work = tmp_path_factory.mktemp("work")
    a = lasso_stream(f"y ~ {rhs} | g + h", df, workdir=work, verbose=False)
    b = elastic_net_stream(f"y ~ {rhs}", df, unpenalized=["x1"], workdir=work,
                           verbose=False)
    return a, b, df, rhs, work


def test_frame_content(fits):
    a, b, *_ = fits
    t = etable([a, b], type="df")
    assert t.columns == ["section", "term", "(1)", "(2)"]
    coef = t.filter(t["section"] == "coef")
    # every selected term, in design order, blank where a fit did not select it
    selected = [n for n in ["Intercept", *a.coefnames] if n in set(a.selected())
                or n in set(b.selected()) or (n == "Intercept")]
    assert coef["term"].to_list() == selected
    for row in coef.iter_rows(named=True):
        if row["term"] in a.coefnames:
            assert (row["(1)"] == "") == (a.coef()[row["term"]] == 0.0)
    x1 = coef.filter(coef["term"] == "x1")["(2)"].item()
    assert x1.endswith("†")                                   # unpenalized
    fe = t.filter(t["section"] == "fe")
    assert fe["term"].to_list() == ["g", "h"] and fe["(2)"].to_list() == ["-", "-"]
    stats = dict(zip(t.filter(t["section"] == "stats")["term"],
                     t.filter(t["section"] == "stats")["(1)"], strict=True))
    assert stats["Method"] == "Lasso" and stats["Chosen by"] == "CV, lambda_min"
    assert stats["Selected"] == f"{len(a.selected())} of {len(a.coefnames)}"
    assert stats["Observations"] == f"{a.n_obs:,}"


def test_which_puts_penalties_side_by_side(fits):
    a, *_ = fits
    t = etable(a, which=["lambda_min", "lambda_1se"], type="df")
    rule = t.filter(t["term"] == "Chosen by")
    assert rule["(1)"].item() == "CV, lambda_min" and rule["(2)"].item() == "CV, lambda_1se"
    n = t.filter(t["term"] == "Selected")
    assert n["(1)"].item().split()[0] == str(len(a.selected("lambda_min")))
    assert n["(2)"].item().split()[0] == str(len(a.selected("lambda_1se")))


def test_keep_drop_labels(fits):
    a, b, *_ = fits
    t = etable([a, b], type="df", keep=["^x[0-5]$"], drop="x2", labels={"x0": "Zero"},
               felabels={"g": "Group"}, show_intercept=False)
    terms = t.filter(t["section"] == "coef")["term"].to_list()
    assert "Zero" in terms and "x2" not in terms and "Intercept" not in terms
    assert all(term == "Zero" or term in {"x1", "x3", "x4", "x5"} for term in terms)
    assert "Group" in t.filter(t["section"] == "fe")["term"].to_list()
    assert t.filter(t["section"] == "fe").height == 2
    assert etable(a, type="df", show_fe=False).filter(
        etable(a, type="df", show_fe=False)["section"] == "fe").height == 0


def test_output_types(fits, tmp_path):
    a, b, *_ = fits
    gt = etable([a, b], notes="Simulated data.")
    assert type(gt).__name__ == "GT"
    html = etable([a, b], type="html", notes="Simulated data.", file_name=tmp_path / "t.html")
    assert "Simulated data." in html and (tmp_path / "t.html").read_text() == html
    md = etable([a, b], type="md")
    assert md.startswith("| | y (1) | y (2) |") and "† unpenalized." in md
    tex = etable(a, type="tex")
    assert "\\begin{tabular" in tex and "Fixed effects" in tex
    etable(a, type="gt", file_name=tmp_path / "g.html")
    assert (tmp_path / "g.html").read_text().lstrip().startswith("<")


def test_errors(fits):
    a, b, df, rhs, work = fits
    with pytest.raises(ValueError, match="type"):
        etable(a, type="xlsx")
    with pytest.raises(ValueError, match="model_heads"):
        etable([a, b], model_heads=["only one"])
    ds = double_selection_stream("y ~ x0", df, controls=" + ".join(f"x{j}" for j in
                                                                 range(1, 12)),
                                 workdir=work, verbose=False)
    with pytest.raises(TypeError, match="hdfe_stream.etable"):
        etable([a, ds])
