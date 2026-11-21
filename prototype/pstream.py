"""Phase 0 prototype: lasso and elastic net with K-fold cross-validation from
one streaming pass over Parquet.

The pass accumulates one augmented Gram matrix [1, x, y]'[1, x, y] per fold.
Everything after that (standardization, the penalty path, the cross-validated
error, the final fit) is computed from those K small matrices.

Objective, on covariates standardized to unit variance (1/n), as in
scikit-learn's ElasticNet and glmnet's lasso:

    1/(2n) ||y - b0 - X b||^2 + lam * (l1_ratio ||b||_1 + (1 - l1_ratio)/2 ||b||^2)

Coefficients are reported on the original scale.
"""

from __future__ import annotations

import glob
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numba as nb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.linalg.blas import dsyrk

# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer, vectorized (uint64 arithmetic wraps)."""
    x = x + _M1
    x = (x ^ (x >> np.uint64(30))) * _M2
    x = (x ^ (x >> np.uint64(27))) * _M3
    return x ^ (x >> np.uint64(31))


def _batches(data, columns, batch_rows):
    if isinstance(data, pa.Table):
        yield from data.select(columns).to_batches(max_chunksize=batch_rows)
        return
    if hasattr(data, "to_arrow"):  # polars DataFrame
        yield from data.select(columns).to_arrow().to_batches(max_chunksize=batch_rows)
        return
    paths = sorted(glob.glob(data)) if isinstance(data, str) else list(data)
    if not paths:
        raise FileNotFoundError(data)
    for path in paths:
        yield from pq.ParquetFile(path).iter_batches(
            batch_size=batch_rows, columns=columns, use_threads=False)


def _prefetch(gen, depth=2):
    """Run a generator on a background thread (Parquet decoding releases the GIL)."""
    import queue
    import threading
    q = queue.Queue(maxsize=depth)
    done = object()

    def work():
        try:
            for item in gen:
                q.put(item)
        except BaseException as e:  # surfaced in the consumer
            q.put(e)
        q.put(done)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _prepared(data, cols, k, batch_rows, n_folds, fold_by, salt, state):
    """Decode, shift, and order each batch by fold: all on the reader thread.

    Yields (m, src, order, bounds): ``src`` is the batch's shifted [x, y] in
    Fortran order, rows in file order; ``order`` sorts its rows by fold.
    """
    row0 = 0
    for batch in _batches(data, cols, batch_rows):
        m = batch.num_rows
        if m == 0:
            continue
        arrays = [batch.column(j).to_numpy(zero_copy_only=False) for j in range(k + 1)]
        if state.get("shift") is None:
            shift = np.zeros(k + 2)
            shift[1:] = [a.mean() for a in arrays]
            state["shift"] = shift
        shift = state["shift"]
        src = np.empty((m, k + 1), order="F")
        for j, a in enumerate(arrays):
            np.subtract(a, shift[j + 1], out=src[:, j])
        if fold_by is None:
            key = np.arange(row0, row0 + m, dtype=np.uint64)
        else:
            key = batch.column(k + 1).to_numpy(zero_copy_only=False).astype(np.uint64)
        fold = (_mix64(key ^ salt) % np.uint64(n_folds)).astype(np.intp)
        order = np.argsort(fold, kind="stable")
        bounds = np.zeros(n_folds + 1, dtype=np.int64)
        np.cumsum(np.bincount(fold, minlength=n_folds), out=bounds[1:])
        row0 += m
        yield m, src, order, bounds


@nb.njit(parallel=True, cache=True, nogil=True)
def _scatter_by_fold(src, order, bounds, out):
    """Copy rows into one Fortran-order block per fold, with a leading 1s column.

    Fold f's block is out[p*lo_f : p*hi_f] viewed as (hi_f - lo_f, p), Fortran.
    """
    m, q = src.shape
    p = q + 1
    n_folds = bounds.shape[0] - 1
    for c in nb.prange(p * n_folds):
        f = c // p
        j = c % p
        lo = bounds[f]
        hi = bounds[f + 1]
        mf = hi - lo
        base = p * lo + j * mf
        if j == 0:
            for i in range(mf):
                out[base + i] = 1.0
        else:
            col = src[:, j - 1]
            for i in range(mf):
                out[base + i] = col[order[lo + i]]


@dataclass
class FoldGrams:
    grams: np.ndarray      # (K, p, p), p = k + 2, order [1, x..., y], shifted data
    shift: np.ndarray      # (p,), subtracted from every row before accumulating
    names: list[str]
    seconds: float = 0.0
    profile: dict = field(default_factory=dict)

    @property
    def n_folds(self):
        return self.grams.shape[0]

    @property
    def counts(self):
        return self.grams[:, 0, 0]

    def total(self):
        return self.grams.sum(axis=0)

    def training(self, f):
        """Sum of the other folds (never total minus fold)."""
        keep = [g for i, g in enumerate(self.grams) if i != f]
        return np.sum(keep, axis=0)


def _accumulate(G, Z, panel=256):
    """G += Z'Z (upper triangle; G and Z Fortran order).

    OpenBLAS's dsyrk is slow for wide Z, so above one panel the upper
    triangle is formed from panel-by-panel dgemm calls.
    """
    p = Z.shape[1]
    if p <= panel:
        dsyrk(1.0, Z, beta=1.0, c=G, trans=1, overwrite_c=1)
        return
    edges = list(range(0, p, panel)) + [p]
    for a in range(len(edges) - 1):
        rows = slice(edges[a], edges[a + 1])
        z_rows = Z[:, rows]
        for b in range(a, len(edges) - 1):
            cols = slice(edges[b], edges[b + 1])
            G[rows, cols] += z_rows.T @ Z[:, cols]


def default_batch_rows(k, batch_bytes=256e6):
    """Rows per batch: about ``batch_bytes`` of design, never above 262,144."""
    return int(max(4096, min(262_144, batch_bytes // (8 * (k + 2)))))


def fold_grams(data, y, x, n_folds=5, fold_by=None, seed=0,
               batch_rows=None) -> FoldGrams:
    """One pass over the data: the augmented Gram matrix of each fold.

    Folds are a hash of the row's position (``fold_by=None``) or of an
    integer column, such as a cluster id, so that whole clusters share a fold.
    Each row is shifted by the first batch's means before it is accumulated,
    which keeps the later centering from cancelling digits.
    """
    t0 = time.perf_counter()
    k = len(x)
    p = k + 2
    if batch_rows is None:
        batch_rows = default_batch_rows(k)
    t_wait = t_scatter = t_syrk = 0.0
    cols = list(x) + [y] + ([fold_by] if fold_by is not None else [])
    grams = [np.zeros((p, p), order="F") for _ in range(n_folds)]
    salt = _mix64(np.array([seed], dtype=np.uint64))[0]
    state = {}
    flat = np.empty(0)
    it = _prefetch(_prepared(data, cols, k, batch_rows, n_folds, fold_by, salt, state))
    while True:
        ta = time.perf_counter()
        item = next(it, None)
        tb = time.perf_counter()
        t_wait += tb - ta
        if item is None:
            break
        m, src, order, bounds = item
        if flat.shape[0] < m * p:
            flat = np.empty(m * p)
        _scatter_by_fold(src, order, bounds, flat)
        tc = time.perf_counter()
        t_scatter += tc - tb
        for f in range(n_folds):
            lo, hi = bounds[f], bounds[f + 1]
            if hi > lo:
                block = flat[p * lo:p * hi].reshape((hi - lo, p), order="F")
                _accumulate(grams[f], block)
        t_syrk += time.perf_counter() - tc
    shift = state["shift"]
    out = np.empty((n_folds, p, p))
    for f, g in enumerate(grams):
        u = np.triu(g)
        out[f] = u + np.triu(u, 1).T
    fg = FoldGrams(out, shift, list(x), time.perf_counter() - t0)
    fg.profile = {"wait_for_reader": t_wait, "scatter": t_scatter, "syrk": t_syrk,
                  "batch_rows": batch_rows}
    return fg


# ---------------------------------------------------------------------------
# Coordinate descent on a correlation matrix (covariance updates)
# ---------------------------------------------------------------------------


@nb.njit(cache=True, nogil=True)
def _update(j, b, g, R, l1, l2):
    bj = b[j]
    z = g[j] + bj                      # R[j, j] == 1
    if z > l1:
        nbj = (z - l1) / (1.0 + l2)
    elif z < -l1:
        nbj = (z + l1) / (1.0 + l2)
    else:
        nbj = 0.0
    d = nbj - bj
    if d != 0.0:
        b[j] = nbj
        row = R[j]
        for i in range(g.shape[0]):
            g[i] -= d * row[i]
    return d


@nb.njit(cache=True, nogil=True)
def enet_path(R, r, lambdas, l1_ratio, tol, max_sweeps, usable):
    """Elastic-net path by coordinate descent with covariance updates.

    R: correlation matrix of the covariates, r: their covariance with y
    divided by their sd. Maintains g = r - R b, so a coordinate update is
    O(k) and a sweep with no change is O(k) in total. Glmnet's strategy:
    sweep everything, iterate on the active set to convergence, repeat until
    a full sweep adds nothing.
    """
    k = R.shape[0]
    L = lambdas.shape[0]
    B = np.zeros((L, k))
    b = np.zeros(k)
    g = r.copy()
    is_active = np.zeros(k, dtype=np.bool_)
    active = np.empty(k, dtype=np.int64)
    n_active = 0
    sweeps = 0
    for li in range(L):
        lam = lambdas[li]
        l1 = lam * l1_ratio
        l2 = lam * (1.0 - l1_ratio)
        while sweeps < max_sweeps:
            dmax = 0.0
            for j in range(k):
                if not usable[j]:
                    continue
                d = _update(j, b, g, R, l1, l2)
                if d != 0.0:
                    if d * d > dmax:
                        dmax = d * d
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
                    d = _update(active[a], b, g, R, l1, l2)
                    if d * d > dmax:
                        dmax = d * d
                sweeps += 1
                if dmax < tol:
                    break
        B[li] = b
    return B, sweeps


# ---------------------------------------------------------------------------
# From a Gram matrix to a path
# ---------------------------------------------------------------------------


@dataclass
class _Moments:
    n: float
    mean: np.ndarray     # shifted means, (p,)
    sd: np.ndarray       # covariates' sd (1/n)
    usable: np.ndarray
    R: np.ndarray
    r: np.ndarray
    var_y: float


def _moments(G) -> _Moments:
    n = G[0, 0]
    mean = G[0] / n
    k = G.shape[0] - 2
    cov = G[1:, 1:] / n - np.outer(mean[1:], mean[1:])
    cxx = cov[:k, :k]
    var = np.diag(cxx).copy()
    usable = var > 1e-12 * np.maximum(1.0, np.abs(mean[1:k + 1]) ** 2)
    sd = np.where(usable, np.sqrt(np.where(usable, var, 1.0)), 1.0)
    R = cxx / np.outer(sd, sd)
    np.fill_diagonal(R, 1.0)
    R[~usable] = 0.0
    R[:, ~usable] = 0.0
    r = np.where(usable, cov[:k, k] / sd, 0.0)
    return _Moments(n, mean, sd, usable, np.ascontiguousarray(R), r, cov[k, k])


def lambda_grid(m: _Moments, l1_ratio, n_lambdas, min_ratio):
    k = m.r.shape[0]
    if min_ratio is None:
        min_ratio = 1e-4 if m.n > k else 1e-2
    lam_max = np.max(np.abs(m.r)) / max(l1_ratio, 1e-3)
    return lam_max * np.geomspace(1.0, min_ratio, n_lambdas)


def _fit(G, lambdas, l1_ratio, tol, max_sweeps):
    m = _moments(G)
    Bs, sweeps = enet_path(m.R, m.r, lambdas, l1_ratio, tol * m.var_y,
                           max_sweeps, m.usable)
    beta = Bs / m.sd                                   # original scale
    k = beta.shape[1]
    b0_shifted = m.mean[k + 1] - beta @ m.mean[1:k + 1]
    return beta, b0_shifted, sweeps


def _holdout_sse(G, beta, b0_shifted):
    """Sum of squared errors of each fit on the rows behind Gram G."""
    L, k = beta.shape
    V = np.empty((L, k + 2))
    V[:, 0] = -b0_shifted
    V[:, 1:k + 1] = -beta
    V[:, k + 1] = 1.0
    return np.einsum("lp,pq,lq->l", V, G, V)


@dataclass
class PathCV:
    names: list[str]
    lambdas: np.ndarray
    coef_path: np.ndarray          # (L, k), full data
    intercept_path: np.ndarray     # (L,)
    cv_mean: np.ndarray            # (L,) mean squared error
    cv_sd: np.ndarray              # (L,) its standard error
    l1_ratio: float
    n_obs: int
    timings: dict = field(default_factory=dict)

    @property
    def index_min(self):
        return int(np.argmin(self.cv_mean))

    @property
    def index_1se(self):
        i = self.index_min
        ok = self.cv_mean <= self.cv_mean[i] + self.cv_sd[i]
        return int(np.argmax(ok))     # the first, i.e. largest, lambda that qualifies

    @property
    def lambda_min(self):
        return self.lambdas[self.index_min]

    @property
    def lambda_1se(self):
        return self.lambdas[self.index_1se]

    def coef(self, which="min"):
        i = self.index_min if which == "min" else self.index_1se
        return self.intercept_path[i], self.coef_path[i]

    def selected(self, which="min"):
        _, b = self.coef(which)
        return [nm for nm, v in zip(self.names, b, strict=True) if v != 0.0]


def path_cv(fg: FoldGrams, l1_ratio=1.0, n_lambdas=100, lambda_min_ratio=None,
            tol=1e-7, max_sweeps=100_000, n_threads=None) -> PathCV:
    t0 = time.perf_counter()
    G = fg.total()
    m_full = _moments(G)
    lambdas = lambda_grid(m_full, l1_ratio, n_lambdas, lambda_min_ratio)
    K = fg.n_folds

    def one(f):
        if f == K:
            return _fit(G, lambdas, l1_ratio, tol, max_sweeps)
        beta, b0, _ = _fit(fg.training(f), lambdas, l1_ratio, tol, max_sweeps)
        return _holdout_sse(fg.grams[f], beta, b0)

    with ThreadPoolExecutor(max_workers=n_threads or min(K + 1, 8)) as ex:
        results = list(ex.map(one, range(K + 1)))
    beta, b0_shifted, sweeps = results[K]
    sse = np.array(results[:K])                       # (K, L)
    n_f = fg.counts
    mse_f = sse / n_f[:, None]
    cv_mean = sse.sum(axis=0) / n_f.sum()
    w = n_f / n_f.sum()
    cv_sd = np.sqrt((w[:, None] * (mse_f - cv_mean) ** 2).sum(axis=0) / (K - 1))
    k = beta.shape[1]
    intercept = b0_shifted + fg.shift[k + 1] - beta @ fg.shift[1:k + 1]
    return PathCV(fg.names, lambdas, beta, intercept, cv_mean, cv_sd, l1_ratio,
                  int(round(G[0, 0])),
                  {"pass": fg.seconds, "solve": time.perf_counter() - t0,
                   "sweeps_full_fit": int(sweeps), **fg.profile})


def elastic_net_cv(data, y, x, l1_ratio=1.0, n_folds=5, fold_by=None, seed=0,
                   n_lambdas=100, lambda_min_ratio=None, tol=1e-7,
                   batch_rows=None, n_threads=None) -> PathCV:
    fg = fold_grams(data, y, x, n_folds=n_folds, fold_by=fold_by, seed=seed,
                    batch_rows=batch_rows)
    return path_cv(fg, l1_ratio=l1_ratio, n_lambdas=n_lambdas,
                   lambda_min_ratio=lambda_min_ratio, tol=tol,
                   n_threads=n_threads)


def lasso_cv(data, y, x, **kwargs) -> PathCV:
    return elastic_net_cv(data, y, x, l1_ratio=1.0, **kwargs)
