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
rows that `cross_products` saved, read a batch at a time.
"""

from __future__ import annotations

import numba as nb
import numpy as np
import polars as pl
from scipy.stats import norm

from ._fit import penalty_factors
from ._solver import Moments, fit_path, moments
from ._subset import row_batches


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


@nb.njit(parallel=True, cache=True)
def _resid(V, y, w, nz, bnz, c0, square):
    """w e (or w e^2), e = y - c0 - V[:, nz] @ bnz."""
    n = V.shape[0]
    r = np.empty(n)
    for i in nb.prange(n):
        e = y[i] - c0
        for k in range(len(nz)):
            e -= bnz[k] * V[i, nz[k]]
        r[i] = w[i] * e * e if square else w[i] * e
    return r


@nb.njit(parallel=True, cache=True)
def _add_squares(V, r, mu, out, nt):
    """out_j += sum_i r_i (V_ij - mu_j)^2: each of `nt` threads a block of rows."""
    n, p = V.shape
    part = np.zeros((nt, p))
    step = (n + nt - 1) // nt
    for t in nb.prange(nt):
        for i in range(t * step, min(n, (t + 1) * step)):
            ri = r[i]
            for j in range(p):
                x = V[i, j] - mu[j]
                part[t, j] += ri * x * x
    for t in range(nt):
        out += part[t]


@nb.njit(parallel=True, cache=True)
def _add_by_cluster(V, r, mu, g, out, nt):
    """out[g_i, j] += r_i (V_ij - mu_j): each of `nt` threads a block of columns."""
    n, p = V.shape
    step = (p + nt - 1) // nt
    for t in nb.prange(nt):
        lo, hi = t * step, min(p, (t + 1) * step)
        for i in range(n):
            ri, gi = r[i], g[i]
            for j in range(lo, hi):
                out[gi, j] += ri * (V[i, j] - mu[j])


class _ClusterCodes:
    """Codes 0, 1, ... for the clusters (combinations of the `cluster`
    columns), the same in every batch."""

    def __init__(self, cluster):
        self.cluster, self.known, self.n = list(cluster), None, 0

    def __call__(self, frame: pl.DataFrame) -> np.ndarray:
        keys = frame.select(self.cluster)
        new = keys.unique(maintain_order=True)
        if self.known is not None:
            new = new.join(self.known, on=self.cluster, how="anti")
        if new.height:
            new = new.with_columns(pl.int_range(self.n, self.n + new.height,
                                                dtype=pl.Int64).alias("__ps_code"))
            self.n += new.height
            self.known = new if self.known is None else pl.concat([self.known, new])
        return (keys.join(self.known, on=self.cluster, how="left", maintain_order="left")
                    .get_column("__ps_code").to_numpy())


def _loadings(cp, m: Moments, names, depvar, b_scaled, weight, cluster):
    """sqrt(mean(w x_j^2 e^2)), or with clusters sqrt(sum_g (sum_i w x_j e)^2 / W),
    x_j centered, e = y - b0 - x'b; one pass over `cp`'s saved rows, a batch
    at a time (`row_batches`)."""
    mean_y, mean_x = float(m.mean[0]), np.ascontiguousarray(m.mean[1:], dtype=float)
    b = b_scaled / m.scale
    nz = np.flatnonzero(b).astype(np.int64)
    bnz = np.ascontiguousarray(b[nz], dtype=float)
    c0 = mean_y - float(bnz @ mean_x[nz])
    p = len(names)
    s = np.zeros(p)
    codes = _ClusterCodes(cluster) if cluster is not None else None
    by_cluster = np.zeros((0, p))
    for lf in row_batches(cp):
        frame = lf.collect()
        if frame.height == 0:
            continue
        V = frame.select(names).to_numpy(order="c").astype(np.float64, copy=False)
        y = frame.get_column(depvar).to_numpy().astype(np.float64)
        w = (frame.get_column(weight).to_numpy().astype(np.float64) if weight
             else np.ones(frame.height))
        r = _resid(V, y, w, nz, bnz, c0, codes is None)
        if codes is None:
            _add_squares(V, r, mean_x, s, nb.get_num_threads())
            continue
        g = codes(frame)
        if codes.n > by_cluster.shape[0]:
            grown = np.zeros((max(codes.n, 2 * by_cluster.shape[0]), p))
            grown[:by_cluster.shape[0]] = by_cluster
            by_cluster = grown
        _add_by_cluster(V, r, mean_x, g, by_cluster, nb.get_num_threads())
    if codes is not None:
        s = (by_cluster[:codes.n] ** 2).sum(axis=0)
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
    weight = cp.weight_column
    b = _start(m, 5)
    ups = _loadings(cp, m, names, design.depvar, b, weight, cluster)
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
        ups = _loadings(cp, m, names, design.depvar, b, weight, cluster)
        if abs(s0 - s1) < loadings_tol:
            break
        s0 = s1
    lam_final, pf_final = last
    info = {"rigorous": {"c": c, "gamma": float(gamma), "lambda0_hdm": float(
        2 * c * np.sqrt(n) * norm.ppf(1 - gamma / (2 * p))), "iterations": len(history),
        "history": history, "cluster": cluster}}
    return lam_final, pf_final, info
