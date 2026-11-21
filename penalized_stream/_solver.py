"""Penalized least squares from cross-products.

Everything here works on the moments of one sample (a fold's training rows,
or all of them): the weighted covariance matrix of the covariates C, their
covariance with the outcome c, and the outcome's variance. The objective,
for coefficients b on the scale of the (optionally standardized) covariates,
is

    1/2 (b'C b - 2 c'b + var_y) + lam * sum_j pf_j (a |b_j| + (1 - a)/2 b_j^2)

which is 1/(2W) sum_i w_i (y_i - b0 - x_i'b)^2 plus the penalty, W the sum of
the weights: scikit-learn's ElasticNet objective (and glmnet's, for the lasso).
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np


@dataclass
class Moments:
    """One sample's centered moments, from its cross-products."""

    W: float               # sum of weights
    n: int                 # rows
    mean: np.ndarray       # (1 + k,), [y, x...] (of the stored, shifted values)
    scale: np.ndarray      # (k,) the covariates' divisors (sd, or 1)
    usable: np.ndarray     # (k,) variance above the collinearity threshold
    C: np.ndarray          # (k, k) covariance of the scaled covariates
    c: np.ndarray          # (k,) their covariance with y
    var_y: float


def moments(gram, sums, wsum, count, standardize=True, tol=1e-10):
    """Moments of [y, x...] from Sum w v v', Sum w v and Sum w."""
    W = float(wsum)
    mean = sums / W
    cov = gram / W - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    var = np.diag(cov)[1:].copy()
    raw = np.diag(gram)[1:] / W
    usable = var > tol * np.maximum(raw, 1e-300)
    sd = np.sqrt(np.where(usable, var, 1.0))
    scale = sd if standardize else np.ones_like(sd)
    C = cov[1:, 1:] / np.outer(scale, scale)
    c = cov[1:, 0] / scale
    C[~usable] = 0.0
    C[:, ~usable] = 0.0
    c = np.where(usable, c, 0.0)
    if standardize:
        np.fill_diagonal(C, np.where(usable, 1.0, 0.0))
    return Moments(W, int(count), mean, scale, usable, np.ascontiguousarray(C), c,
                   float(cov[0, 0]))


@nb.njit(cache=True, nogil=True)
def _update(j, b, g, C, l1, l2):
    cjj = C[j, j]
    bj = b[j]
    z = g[j] + cjj * bj
    if z > l1:
        nbj = (z - l1) / (cjj + l2)
    elif z < -l1:
        nbj = (z + l1) / (cjj + l2)
    else:
        nbj = 0.0
    d = nbj - bj
    if d != 0.0:
        b[j] = nbj
        row = C[j]
        for i in range(g.shape[0]):
            g[i] -= d * row[i]
    return d


@nb.njit(cache=True, nogil=True)
def enet_path(C, c, b0, lambdas, l1_ratio, pf, usable, tol, max_sweeps):
    """Elastic-net path by coordinate descent with covariance updates.

    Keeps g = c - C b, so an update costs O(k) and a sweep that changes
    nothing O(k) in all; glmnet's strategy of a full sweep, then the active
    set to convergence, until a full sweep adds nothing. `b0` is the start
    (the unpenalized coefficients' least-squares fit). Convergence: every
    C_jj d_j^2 below `tol` (glmnet's test).
    """
    k = C.shape[0]
    L = lambdas.shape[0]
    B = np.zeros((L, k))
    b = b0.copy()
    g = c.copy()
    for j in range(k):
        if b[j] != 0.0:
            for i in range(k):
                g[i] -= b[j] * C[j, i]
    is_active = np.zeros(k, dtype=np.bool_)
    active = np.empty(k, dtype=np.int64)
    n_active = 0
    for j in range(k):
        if usable[j] and (pf[j] == 0.0 or b[j] != 0.0):
            is_active[j] = True
            active[n_active] = j
            n_active += 1
    sweeps = 0
    for li in range(L):
        lam = lambdas[li]
        while sweeps < max_sweeps:
            dmax = 0.0
            for j in range(k):
                if not usable[j]:
                    continue
                d = _update(j, b, g, C, lam * l1_ratio * pf[j], lam * (1.0 - l1_ratio) * pf[j])
                if d != 0.0:
                    if C[j, j] * d * d > dmax:
                        dmax = C[j, j] * d * d
                    if not is_active[j]:
                        is_active[j] = True
                        active[n_active] = j
                        n_active += 1
            sweeps += 1
            if dmax < tol:
                break
            while sweeps < max_sweeps:
                dmax = 0.0
                for a in range(n_active):
                    j = active[a]
                    d = _update(j, b, g, C, lam * l1_ratio * pf[j],
                                lam * (1.0 - l1_ratio) * pf[j])
                    if C[j, j] * d * d > dmax:
                        dmax = C[j, j] * d * d
                sweeps += 1
                if dmax < tol:
                    break
        B[li] = b
    return B, sweeps


def unpenalized_start(m: Moments, pf):
    """Least squares of y on the unpenalized covariates (zeros elsewhere)."""
    b = np.zeros(len(pf))
    u = np.flatnonzero((pf == 0) & m.usable)
    if len(u):
        b[u] = np.linalg.lstsq(m.C[np.ix_(u, u)], m.c[u], rcond=None)[0]
    return b


def lambda_max(m: Moments, pf, l1_ratio, b0):
    """The smallest penalty at which every penalized coefficient is zero
    (for l1_ratio 0, glmnet's convention: as if it were 0.001)."""
    g = m.c - m.C @ b0
    pen = (pf > 0) & m.usable
    if not pen.any():
        return 1.0
    v = np.max(np.abs(g[pen]) / pf[pen])
    return float(v / max(l1_ratio, 1e-3)) if v > 0 else 1.0


def lambda_grid(m: Moments, pf, l1_ratio, n_lambdas, min_ratio, b0):
    k = int(np.sum((pf > 0) & m.usable))
    if min_ratio is None:
        min_ratio = 1e-4 if m.n > k else 1e-2
    top = lambda_max(m, pf, l1_ratio, b0)
    return top * np.geomspace(1.0, min_ratio, n_lambdas)


def fit_path(m: Moments, lambdas, l1_ratio, pf, tol=1e-7, max_sweeps=1_000_000):
    """The path on the covariates' own scale: (L, k) coefficients and the
    (L,) intercepts, for the stored (shifted) values."""
    b0 = unpenalized_start(m, pf)
    if l1_ratio == 0.0:
        Bs = ridge_path(m, lambdas, pf, b0)
        sweeps = 0
    else:
        Bs, sweeps = enet_path(m.C, m.c, b0, np.asarray(lambdas, float), float(l1_ratio),
                               pf.astype(float), m.usable, tol * max(m.var_y, 1e-300),
                               max_sweeps)
    beta = Bs / m.scale
    intercept = m.mean[0] - beta @ m.mean[1:]
    return beta, intercept, sweeps


def ridge_path(m: Moments, lambdas, pf, b0):
    """(C + lam P) b = c for each lam, P = diag(pf): one eigendecomposition
    when every covariate has the same factor, else a solve per lam."""
    k = len(pf)
    out = np.zeros((len(lambdas), k))
    u = np.flatnonzero(m.usable)
    if not len(u):
        return out
    Cu, cu, pu = m.C[np.ix_(u, u)], m.c[u], pf[u]
    if np.all(pu == pu[0]) and pu[0] > 0:
        vals, vecs = np.linalg.eigh(Cu)
        proj = vecs.T @ cu
        for i, lam in enumerate(lambdas):
            out[i, u] = vecs @ (proj / (vals + lam * pu[0]))
        return out
    for i, lam in enumerate(lambdas):
        out[i, u] = np.linalg.solve(Cu + lam * np.diag(pu), cu)
    return out


def enet_df(m: Moments, beta_scaled, lam, l1_ratio, pf):
    """Degrees of freedom of an elastic-net fit: the number of nonzero
    coefficients for the lasso; tr((C_AA + lam (1-a) P_A)^-1 C_AA) on the
    active set A otherwise (Zou, Hastie and Tibshirani 2007)."""
    A = np.flatnonzero(beta_scaled != 0)
    if not len(A):
        return 0.0
    if l1_ratio == 1.0:
        return float(len(A))
    CA = m.C[np.ix_(A, A)]
    P = np.diag(pf[A]) * lam * (1.0 - l1_ratio)
    return float(np.trace(np.linalg.solve(CA + P, CA)))


def augmented(gram, sums, wsum):
    """[[W, s'], [s, G]]: the cross-products of [1, y, x...]."""
    q = gram.shape[0]
    M = np.empty((q + 1, q + 1))
    M[0, 0] = wsum
    M[0, 1:] = sums
    M[1:, 0] = sums
    M[1:, 1:] = gram
    return M


def sse(M, beta, intercept):
    """Sum w (y - b0 - x'b)^2 for each row of `beta` (L, k), from the
    augmented cross-products of [1, y, x...]."""
    L, k = beta.shape
    V = np.empty((L, k + 2))
    V[:, 0] = -intercept
    V[:, 1] = 1.0
    V[:, 2:] = -beta
    return np.einsum("lp,pq,lq->l", V, M, V)
