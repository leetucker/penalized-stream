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
from hdfe_stream.core.utils import single_blas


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
    nothing O(k) in all (the covariance updates of Friedman, Hastie and
    Tibshirani 2010), with their active-set strategy: a full sweep, then the active set to convergence, until a full
    sweep adds nothing. `b0` is the start (the unpenalized coefficients'
    least-squares fit). Convergence: every C_jj d_j^2 below `tol` (twice a
    coordinate's decrease in the objective).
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


ANDERSON = 5


@nb.njit(cache=True, nogil=True)
def _quad_objective(b, c, g, pf, usable, a, r):
    """1/2 b'Cb - c'b + the penalty, from g = c - C b."""
    f = 0.0
    for j in range(b.shape[0]):
        f -= 0.5 * b[j] * (c[j] + g[j])
        if usable[j] and pf[j] > 0.0:
            f += pf[j] * (a * abs(b[j]) + 0.5 * r * b[j] * b[j])
    return f


@nb.njit(cache=True, nogil=True)
def enet_solve(C, c, b0, lam, l1_ratio, pf, usable, tol, max_sweeps):
    """One penalty's elastic net, min 1/2 b'Cb - c'b + penalty, by
    coordinate descent with covariance updates as `enet_path` (a full sweep,
    then the active set to convergence, until a full sweep adds nothing; the
    same convergence test), with Anderson extrapolation of the active-set
    sweeps (Bertrand and Massias 2021): on correlated columns coordinate
    descent converges linearly and slowly, along a few directions that the
    last ANDERSON + 1 iterates reveal; the extrapolated point is kept when it
    lowers the objective. A coordinate whose curvature (plus its ridge) is not
    positive is held: with a fixed effect profiled out, a column the groups
    all but determine has no information left, and rounding can make its
    curvature slightly negative. Returns (b, sweeps)."""
    k = C.shape[0]
    a = lam * l1_ratio
    r = lam * (1.0 - l1_ratio)
    b = b0.copy()
    g = c.copy()
    for j in range(k):
        if b[j] != 0.0:
            for i in range(k):
                g[i] -= b[j] * C[j, i]
    ok = np.empty(k, dtype=np.bool_)
    for j in range(k):
        ok[j] = usable[j] and C[j, j] + r * pf[j] > 0.0
    is_active = np.zeros(k, dtype=np.bool_)
    active = np.empty(k, dtype=np.int64)
    n_active = 0
    for j in range(k):
        if ok[j] and (pf[j] == 0.0 or b[j] != 0.0):
            is_active[j] = True
            active[n_active] = j
            n_active += 1
    H = np.empty((ANDERSON + 1, k))
    M = np.empty((ANDERSON, ANDERSON))
    ge = np.empty(k)
    sweeps = 0
    while sweeps < max_sweeps:
        dmax = 0.0
        for j in range(k):
            if not ok[j]:
                continue
            d = _update(j, b, g, C, a * pf[j], r * pf[j])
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
        nh = 0
        H[0] = b
        while sweeps < max_sweeps:
            dmax = 0.0
            for q in range(n_active):
                j = active[q]
                d = _update(j, b, g, C, a * pf[j], r * pf[j])
                if C[j, j] * d * d > dmax:
                    dmax = C[j, j] * d * d
            sweeps += 1
            if dmax < tol:
                break
            nh += 1
            H[nh] = b
            if nh == ANDERSON:
                nh = 0
                for x in range(ANDERSON):
                    for y in range(x, ANDERSON):
                        acc = 0.0
                        for q in range(n_active):
                            j = active[q]
                            acc += (H[x + 1, j] - H[x, j]) * (H[y + 1, j] - H[y, j])
                        M[x, y] = acc
                        M[y, x] = acc
                tr = 0.0
                for x in range(ANDERSON):
                    tr += M[x, x]
                if tr > 0.0 and np.all(np.isfinite(M)):
                    for x in range(ANDERSON):
                        M[x, x] += 1e-10 * tr
                    z = np.linalg.solve(M, np.ones(ANDERSON))
                    zs = np.sum(z)
                    if zs != 0.0 and np.all(np.isfinite(z)):
                        be = np.zeros(k)
                        for x in range(ANDERSON):
                            be += (z[x] / zs) * H[x + 1]
                        for j in range(k):
                            if not is_active[j]:
                                be[j] = b[j]
                        for i in range(k):
                            acc = c[i]
                            for q in range(n_active):
                                j = active[q]
                                acc -= C[i, j] * be[j]
                            for j in range(k):
                                if not is_active[j] and be[j] != 0.0:
                                    acc -= C[i, j] * be[j]
                            ge[i] = acc
                        if (_quad_objective(be, c, ge, pf, usable, a, r)
                                < _quad_objective(b, c, g, pf, usable, a, r)):
                            b[:] = be
                            g[:] = ge
                H[0] = b
    return b, sweeps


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
    # as products: einsum("lp,pq,lq->l") loops without BLAS, about 10 times slower
    return ((V @ M) * V).sum(axis=1)


# ---------------------------------------------------------------------------
# The group lasso: each group's covariates orthonormalized, then block
# coordinate descent (grpreg's group lasso, Breheny and Huang 2015)
# ---------------------------------------------------------------------------


@dataclass
class GroupBasis:
    """Each group's columns orthonormalized: b_scaled = T @ b_tilde, and in
    the new coordinates each group's block of the covariance is the identity."""

    T: np.ndarray           # (k, r)
    T_inv: np.ndarray       # (r, k) its pseudo-inverse: b_tilde = T_inv @ b_scaled
    C: np.ndarray           # (r, r) T' C T
    c: np.ndarray           # (r,)   T' c
    starts: np.ndarray      # (G + 1,) each group's columns in the new coordinates
    weights: np.ndarray     # (G,) sqrt(rank) for a penalized group, 0 unpenalized
    rank: np.ndarray        # (G,)


def group_basis(m: Moments, ids, pf, tol=1e-10) -> GroupBasis:
    """Orthonormal bases of the groups' columns, from the covariance: the
    eigenvectors of each group's block scaled by its eigenvalues to the -1/2,
    dropping directions with no variance (grpreg drops singular values below
    1e-10). The fit is invariant to rotations within a group, so this gives
    grpreg's solution.

    The eigendecompositions run with BLAS on one thread: OpenBLAS's
    multithreaded LAPACK is many times slower on blocks of this size (about
    40 times on a 530-column block)."""
    k = len(ids)
    cols, starts, weights, ranks = [], [0], [], []
    with single_blas():
        for g in range(int(ids.max()) + 1 if k else 0):
            J = np.flatnonzero((ids == g) & m.usable)
            if not len(J):
                continue
            vals, vecs = np.linalg.eigh(m.C[np.ix_(J, J)])
            keep = vals > tol * max(vals.max(), 1e-300)
            root = np.sqrt(vals[keep])
            cols.append((J, vecs[:, keep] / root, (vecs[:, keep] * root).T))
            starts.append(starts[-1] + len(root))
            ranks.append(len(root))
            weights.append(np.sqrt(len(root)) * float(pf[J[0]]))
    r = starts[-1]
    T = np.zeros((k, r))
    T_inv = np.zeros((r, k))
    for (J, Tg, Tg_inv), s in zip(cols, starts[:-1], strict=True):
        span = np.arange(s, s + Tg.shape[1])
        T[np.ix_(J, span)] = Tg
        T_inv[np.ix_(span, J)] = Tg_inv
    return GroupBasis(T=T, T_inv=T_inv, C=np.ascontiguousarray(T.T @ m.C @ T), c=T.T @ m.c,
                      starts=np.array(starts, dtype=np.int64),
                      weights=np.array(weights, dtype=float),
                      rank=np.array(ranks, dtype=np.int64))


@nb.njit(cache=True, nogil=True)
def _group_update(gi, s, e, b, g, C, w, l1, l2):
    nz = 0.0
    for j in range(s, e):
        z = g[j] + b[j]
        nz += z * z
    nz = np.sqrt(nz)
    if w == 0.0:
        shrink = 1.0
    elif nz > l1 * w:
        shrink = (1.0 - l1 * w / nz) / (1.0 + l2 * w)
    else:
        shrink = 0.0
    change = 0.0
    for j in range(s, e):
        new = shrink * (g[j] + b[j])
        d = new - b[j]
        if d != 0.0:
            b[j] = new
            change += d * d
            row = C[j]
            for i in range(g.shape[0]):
                g[i] -= d * row[i]
    return change


@nb.njit(cache=True, nogil=True)
def group_path(C, c, b0, starts, weights, lambdas, l1_ratio, tol, max_sweeps):
    """The group-lasso path by block coordinate descent, in orthonormalized
    coordinates (each group's block of C is the identity; Simon, Friedman and
    Hastie 2013), with the active-set strategy of `enet_path`, by group. A group's penalty is lam * w_g * (l1_ratio ||b_g|| +
    (1 - l1_ratio)/2 ||b_g||^2), w_g = sqrt(its rank): grpreg's, whose ridge part
    is weighted by the group too. Convergence: every group's squared change
    below `tol`."""
    r = C.shape[0]
    G = starts.shape[0] - 1
    L = lambdas.shape[0]
    B = np.zeros((L, r))
    b = b0.copy()
    g = c.copy()
    for j in range(r):
        if b[j] != 0.0:
            for i in range(r):
                g[i] -= b[j] * C[j, i]
    is_active = np.zeros(G, dtype=np.bool_)
    active = np.empty(G, dtype=np.int64)
    n_active = 0
    for gi in range(G):
        if weights[gi] == 0.0:
            is_active[gi] = True
            active[n_active] = gi
            n_active += 1
    sweeps = 0
    for li in range(L):
        l1 = lambdas[li] * l1_ratio
        l2 = lambdas[li] * (1.0 - l1_ratio)
        while sweeps < max_sweeps:
            dmax = 0.0
            for gi in range(G):
                d = _group_update(gi, starts[gi], starts[gi + 1], b, g, C, weights[gi], l1,
                                  0.0 if weights[gi] == 0.0 else l2)
                if d > 0.0:
                    if d > dmax:
                        dmax = d
                    if not is_active[gi]:
                        is_active[gi] = True
                        active[n_active] = gi
                        n_active += 1
            sweeps += 1
            if dmax < tol:
                break
            while sweeps < max_sweeps:
                dmax = 0.0
                for a in range(n_active):
                    gi = active[a]
                    d = _group_update(gi, starts[gi], starts[gi + 1], b, g, C, weights[gi],
                                      l1, 0.0 if weights[gi] == 0.0 else l2)
                    if d > dmax:
                        dmax = d
                sweeps += 1
                if dmax < tol:
                    break
        B[li] = b
    return B, sweeps


def _group_start(gb: GroupBasis):
    """Least squares on the unpenalized groups, in the new coordinates."""
    b = np.zeros(gb.C.shape[0])
    u = np.concatenate([np.arange(gb.starts[i], gb.starts[i + 1])
                        for i in np.flatnonzero(gb.weights == 0)] or [np.zeros(0, int)])
    u = u.astype(np.int64)
    if len(u):
        b[u] = np.linalg.lstsq(gb.C[np.ix_(u, u)], gb.c[u], rcond=None)[0]
    return b


def group_lambda_max(gb: GroupBasis, l1_ratio):
    g = gb.c - gb.C @ _group_start(gb)
    top = 0.0
    for i in np.flatnonzero(gb.weights > 0):
        s, e = gb.starts[i], gb.starts[i + 1]
        top = max(top, float(np.linalg.norm(g[s:e])) / gb.weights[i])
    return top / max(l1_ratio, 1e-3) if top > 0 else 1.0


def group_fit_path(m: Moments, lambdas, l1_ratio, pf, ids, tol=1e-7, max_sweeps=1_000_000,
                   gb: GroupBasis | None = None):
    """The group-lasso (or group elastic-net) path: (L, k) coefficients on the
    covariates' own scale, (L,) intercepts, sweeps. `gb`: the groups' bases
    for these moments, if already computed."""
    if gb is None:
        gb = group_basis(m, ids, pf)
    Bt, sweeps = group_path(gb.C, gb.c, _group_start(gb), gb.starts, gb.weights,
                            np.asarray(lambdas, float), float(l1_ratio),
                            tol * max(m.var_y, 1e-300), max_sweeps)
    beta = (Bt @ gb.T.T) / m.scale
    intercept = m.mean[0] - beta @ m.mean[1:]
    return beta, intercept, sweeps


def group_df(m: Moments, beta, lambdas, l1_ratio, pf, ids, gb: GroupBasis | None = None):
    """Degrees of freedom along a group path (Breheny and Huang's estimate, as
    grpreg reports it): for each group, its rank times ||b_g|| / ||z_g||, z_g
    the group's unpenalized update at the solution; an unpenalized group
    counts its rank."""
    if gb is None:
        gb = group_basis(m, ids, pf)
    # back to the orthonormal coordinates (T_inv: each group's basis inverted)
    Bt = (beta * m.scale) @ gb.T_inv.T                   # (L, r)
    Z = gb.c - Bt @ gb.C + Bt                            # each group's update, z_g
    out = np.zeros(len(lambdas))
    for i in range(len(gb.weights)):
        s, e = gb.starts[i], gb.starts[i + 1]
        if gb.weights[i] == 0:
            out += gb.rank[i]
            continue
        nb_ = np.linalg.norm(Bt[:, s:e], axis=1)
        nz = np.linalg.norm(Z[:, s:e], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out += np.where(nb_ > 0, gb.rank[i] * nb_ / nz, 0.0)
    return out
