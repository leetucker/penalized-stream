"""cv_fixed_effects="refit": the exact cross-validation with several fixed
effects, against a direct computation with dummy variables."""

from __future__ import annotations

import numpy as np
import pytest

from penalized_stream import lasso_stream
from penalized_stream._folds import fold_of
from penalized_stream._solver import fit_path, moments

from .conftest import simulate_panel


def _dummies(codes, levels):
    D = np.zeros((len(codes), len(levels)))
    D[np.arange(len(codes)), np.searchsorted(levels, codes)] = 1.0
    return D


def _direct_cv(df, names, lambdas, folds, group_fold):
    """Each fold: residualize the training rows by their own fixed effects;
    residualize the held-out rows by the training estimate of h, then (group
    folds) demean them within g, or (row folds) also take out g's estimate."""
    V = df.select(["y", *names]).to_numpy()
    g, h = df["g"].to_numpy(), df["h"].to_numpy()
    pf = np.ones(len(names))
    sse, W = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        gl, hl = np.unique(g[tr]), np.unique(h[tr])
        D = np.column_stack([_dummies(g[tr], gl), _dummies(h[tr], hl)])
        coef = np.linalg.lstsq(D, V[tr], rcond=None)[0]
        R = V[tr] - D @ coef
        G = R.T @ R
        m = moments(G, R.sum(axis=0), float(tr.sum()), int(tr.sum()))
        beta, icpt, _ = fit_path(m, lambdas, 1.0, pf, 1e-22)
        if group_fold:
            Rt = V[te] - _dummies(h[te], hl) @ coef[len(gl):]
            for gv in np.unique(g[te]):
                rows = g[te] == gv
                Rt[rows] -= Rt[rows].mean(axis=0)
        else:
            ok = np.isin(g[te], gl) & np.isin(h[te], hl)
            Gt = np.column_stack([_dummies(g[te][ok], gl), _dummies(h[te][ok], hl)])
            Rt = V[te][ok] - Gt @ coef
        e = Rt[:, :1] - icpt[None, :] - Rt[:, 1:] @ beta.T
        sse.append((e ** 2).sum(axis=0))
        W.append(len(Rt))
    sse, W = np.array(sse), np.array(W, float)
    return sse.sum(axis=0) / W.sum()


@pytest.mark.parametrize("fold_by", [None, "rows"])
def test_refit_matches_direct_computation(workdir, fold_by):
    df, rhs = simulate_panel(n=2500, k=6, seed=8, n_groups=40, n_firms=8)
    fit = lasso_stream(f"y ~ {rhs} | g + h", df, cv_fixed_effects="refit", fold_by=fold_by,
                       n_lambdas=30, tol=1e-22, fixef_rm="none", workdir=workdir,
                       verbose=False)
    assert fit.cv_fixed_effects == "refit"
    if fold_by is None:
        assert fit.fold_by == "g"
        folds = fold_of(df["g"].to_numpy().astype(np.uint64), 5, 0)
    else:
        folds = fold_of(np.arange(len(df), dtype=np.uint64), 5, 0)
    direct = _direct_cv(df, fit.coefnames, fit.lambdas, folds, fold_by is None)
    np.testing.assert_allclose(fit.cv_mean, direct, rtol=1e-7)


def test_refit_and_full_sample_agree_on_the_path(workdir):
    df, rhs = simulate_panel(n=2500, k=6, seed=9, n_groups=40, n_firms=8)
    a = lasso_stream(f"y ~ {rhs} | g + h", df, cv_fixed_effects="refit", n_lambdas=30,
                     workdir=workdir, verbose=False)
    b = lasso_stream(f"y ~ {rhs} | g + h", df, n_lambdas=30, workdir=workdir, verbose=False)
    np.testing.assert_allclose(a.coef_path, b.coef_path)
    assert a.cv_fixed_effects == "refit" and b.cv_fixed_effects == "full_sample"
