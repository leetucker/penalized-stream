"""The plug-in ("rigorous") lasso penalty of Belloni, Chen, Chernozhukov and
Hansen (2012), with heteroskedastic loadings, as hdm's `rlasso` computes it;
and the cluster-robust loadings of Belloni, Chernozhukov, Hansen and Kozbur
(2016).

In hdm's terms the lasso minimizes RSS + sum_j lambda0 * ups_j * |b_j| on
centered covariates, with lambda0 = 2 c sqrt(n) qnorm(1 - gamma / (2p)) and
loadings ups_j = sqrt(mean(x_j^2 e^2)) at the current residuals e. In this
package's terms that is a penalty of c qnorm(1 - gamma / (2p)) / sqrt(n) with
penalty factors ups_j / sd_j. The loadings are iterated as in hdm: residuals
from the five covariates most correlated with the outcome to start, then
post-lasso residuals, until their standard deviation changes by less than
`loadings_tol` (at most `max_iter` lassos); the first lasso uses half the
penalty, as hdm's does. Each iteration is one pass over the residualized
rows that `cross_products` saved.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm

from ._fit import penalty_factors
from ._solver import Moments, fit_path, moments


def _ols(m: Moments, idx):
    """Least squares of y on the covariates `idx`, from the moments (scaled)."""
    b = np.zeros(len(m.c))
    idx = [j for j in idx if m.usable[j]]
    if idx:
        b[idx] = np.linalg.lstsq(m.C[np.ix_(idx, idx)], m.c[idx], rcond=None)[0]
    return b


def _resid_sd(m: Moments, b, n):
    """sqrt(var(e)) with R's n - 1, from the moments."""
    v = m.var_y - 2 * b @ m.c + b @ m.C @ b
    return float(np.sqrt(max(v, 0.0) * n / max(n - 1, 1)))


def _loadings(rows: pl.LazyFrame, m: Moments, names, depvar, b_scaled, weight, cluster):
    """sqrt(mean(w x_j^2 e^2)), or with clusters sqrt(sum_g (sum_i w x_j e)^2 / W),
    x_j centered, e = y - b0 - x'b; one pass over the saved rows."""
    mean_y, mean_x = m.mean[0], m.mean[1:]
    b = b_scaled / m.scale
    e = pl.col(depvar) - float(mean_y)
    for j in np.flatnonzero(b):
        e = e - float(b[j]) * (pl.col(names[j]) - float(mean_x[j]))
    w = pl.col(weight) if weight else pl.lit(1.0)
    xc = [(pl.col(nm) - float(mean_x[j])) for j, nm in enumerate(names)]
    if cluster is None:
        out = rows.select([(w * (x * e) ** 2).sum().alias(f"s{j}")
                           for j, x in enumerate(xc)]).collect(engine="streaming")
        s = np.array(out.row(0), dtype=float)
    else:
        sums = rows.group_by(cluster).agg([(w * x * e).sum().alias(f"s{j}")
                                           for j, x in enumerate(xc)])
        out = sums.select([(pl.col(f"s{j}") ** 2).sum() for j in range(len(names))]) \
                  .collect(engine="streaming")
        s = np.array(out.row(0), dtype=float)
    return np.sqrt(np.maximum(s, 0.0) / m.W)


def _start(m: Moments, number=5):
    """hdm's init_values: least squares on the `number` covariates most
    correlated with the outcome."""
    sd_x = np.sqrt(np.maximum(np.diag(m.C), 1e-300))
    corr = np.where(m.usable, np.abs(m.c) / (sd_x * np.sqrt(max(m.var_y, 1e-300))), -1.0)
    idx = list(np.argsort(-corr, kind="stable")[:min(number, len(corr))])
    return _ols(m, idx)


def rigorous_penalty(design, *, cluster=None, standardize=True, tol=1e-7, c=1.1,
                     gamma=None, max_iter=15, loadings_tol=1e-5):
    """The plug-in penalty and loadings for `design`'s lasso: (penalty,
    penalty factors, info)."""
    cp = design.cp
    names = design.names
    m = moments(cp.total(), cp.sums.sum(axis=0), cp.weight_sums.sum(), int(cp.counts.sum()),
                standardize)
    n = cp.n_obs
    p = int(np.sum(m.usable & (penalty_factors(names, design.unpenalized) > 0)))
    if p == 0:
        raise ValueError("there is no penalized covariate with variation")
    if gamma is None:
        gamma = 0.1 / np.log(n)
    lam = float(c * norm.ppf(1.0 - gamma / (2.0 * p)) / np.sqrt(n))
    rows = cp.rows()
    weight = cp.weight_column
    b = _start(m, 5)
    ups = _loadings(rows, m, names, design.depvar, b, weight, cluster)
    s0 = float(np.sqrt(m.var_y * n / max(n - 1, 1)))
    history = []
    pf = None
    for it in range(1, max_iter + 1):
        pf = penalty_factors(names, design.unpenalized, ups / m.scale)
        lam_it = lam / 2.0 if it == 1 else lam
        beta, _, _ = fit_path(m, np.array([lam_it]), 1.0, pf, tol)
        selected = np.flatnonzero(beta[0] != 0.0)
        b = _ols(m, list(selected))
        s1 = _resid_sd(m, b, n)
        history.append({"iteration": it, "penalty": lam_it, "n_selected": len(selected),
                        "resid_sd": s1})
        last = (lam_it, pf.copy())
        ups = _loadings(rows, m, names, design.depvar, b, weight, cluster)
        if abs(s0 - s1) < loadings_tol:
            break
        s0 = s1
    lam_final, pf_final = last
    info = {"rigorous": {"c": c, "gamma": float(gamma), "lambda0_hdm": float(
        2 * c * np.sqrt(n) * norm.ppf(1 - gamma / (2 * p))), "iterations": len(history),
        "history": history, "cluster": cluster}}
    return lam_final, pf_final, info
