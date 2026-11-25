"""The penalty path, its cross-validation and information criteria, from a
`Design`'s cross-products."""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from hdfe_stream.core.utils import single_blas

from ._solver import (
    augmented,
    enet_df,
    fit_path,
    group_basis,
    group_df,
    group_fit_path,
    group_lambda_max,
    lambda_grid,
    moments,
    sse,
    unpenalized_start,
)

CRITERIA = ("aic", "bic", "ebic", "aicc")
CV_RULES = ("cv", "cv_1se")


@dataclass
class Path:
    """A fitted path and what was computed to choose along it."""

    lambdas: np.ndarray
    coef: np.ndarray              # (L, k), original scale
    intercept: np.ndarray         # (L,), original scale (0 with fixed effects)
    df: np.ndarray                # (L,) degrees of freedom of the penalized fit
    rss: np.ndarray               # (L,) weighted sum of squared residuals
    cv_mean: np.ndarray | None    # (L,) cross-validated mean squared error
    cv_se: np.ndarray | None      # (L,) its standard error
    cv_folds: np.ndarray | None   # (K, L) each fold's mean squared error
    criteria: dict = field(default_factory=dict)  # name -> (L,)
    dropped: list = field(default_factory=list)   # covariates with no variance left
    timings: dict = field(default_factory=dict)


def penalty_factors(names, unpenalized, loadings=None):
    pf = np.ones(len(names)) if loadings is None else np.asarray(loadings, float).copy()
    for u in unpenalized:
        pf[names.index(u)] = 0.0
    return pf


def full_moments(cp, standardize):
    return moments(cp.total(), cp.sums.sum(axis=0), cp.weight_sums.sum(),
                   int(cp.counts.sum()), standardize)


def _unshift(beta, intercept, shift):
    """Coefficients are unchanged by the shift; the intercept moves."""
    return intercept + shift[0] - beta @ shift[1:]


def _criteria(rss, W, N, df, k, extra):
    """AIC, BIC, extended BIC and AICc at each penalty (lassopack's
    definitions, with N log(RSS/W) as the fit term; `extra` counts the
    intercept and the fixed effects, which every fit along the path has)."""
    dft = df + extra
    fit = N * np.log(np.maximum(rss, 1e-300) / W)
    xi = 1.0 - np.log(N) / (2.0 * np.log(k)) if k > 1 else 0.0
    xi = min(max(xi, 0.0), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        aicc = np.where(N - dft - 1 > 0, fit + 2 * dft * N / (N - dft - 1), np.inf)
    return {"aic": fit + 2 * dft, "bic": fit + np.log(N) * dft,
            "ebic": fit + np.log(N) * dft + 2 * xi * dft * np.log(max(k, 1)),
            "aicc": aicc}


def path_function(groups):
    """The path solver: the lasso/elastic net, or with `groups` (an integer
    group id per covariate) the group lasso/elastic net."""
    if groups is None:
        return fit_path

    def grouped(m, lambdas, l1_ratio, pf, tol):
        return group_fit_path(m, lambdas, l1_ratio, pf, groups, tol)

    return grouped


def top_penalty(m, pf, l1_ratio, b0, groups, gb=None):
    if groups is None:
        return lambda_grid(m, pf, l1_ratio, 1, None, b0)[0]
    return group_lambda_max(gb if gb is not None else group_basis(m, groups, pf), l1_ratio)


def path_lambdas(m, pf, l1_ratio, b0, groups, n_lambdas, lambda_min_ratio, gb=None):
    """The default path: from the smallest penalty that keeps every penalized
    coefficient at zero down to `lambda_min_ratio` of it."""
    if groups is None:
        return lambda_grid(m, pf, l1_ratio, n_lambdas, lambda_min_ratio, b0)
    n_pen = int(np.sum((pf > 0) & m.usable))
    ratio = lambda_min_ratio if lambda_min_ratio is not None else (
        1e-4 if m.n > n_pen else 1e-2)
    return top_penalty(m, pf, l1_ratio, b0, groups, gb) * np.geomspace(1.0, ratio, n_lambdas)


def fit(design, *, l1_ratio, penalty, n_lambdas, lambda_min_ratio, standardize, tol,
        n_threads=None, loadings=None, cv=True, groups=None) -> Path:
    t0 = time.perf_counter()
    cp = design.cp
    names = design.names
    k = len(names)
    pf = penalty_factors(names, design.unpenalized, loadings)
    m = full_moments(cp, standardize)
    dropped = [nm for nm, ok in zip(names, m.usable, strict=True) if not ok]
    if dropped:
        warnings.warn(f"{len(dropped)} covariates have no variation left after the fixed "
                      f"effects and are dropped: {dropped}", stacklevel=3)
    b0 = unpenalized_start(m, pf)
    solve = path_function(groups)
    # the full sample's group bases, shared by the top penalty, the fit and its df
    gb = group_basis(m, groups, pf) if groups is not None else None
    if isinstance(penalty, (int, float)) and not isinstance(penalty, bool):
        if penalty < 0:
            raise ValueError("a penalty value must be nonnegative")
        top = top_penalty(m, pf, l1_ratio, b0, groups, gb)
        if penalty >= top:
            lambdas = np.array([float(penalty)])
        else:   # warm starts down to the value
            lambdas = np.geomspace(top, max(float(penalty), top * 1e-12), 20)
            lambdas[-1] = float(penalty)
    else:
        lambdas = path_lambdas(m, pf, l1_ratio, b0, groups, n_lambdas, lambda_min_ratio, gb)
    K = cp.n_splits
    do_cv = cv and K > 1 and design.n_folds > 1

    def one(f):
        if f is None:
            if gb is not None:
                return group_fit_path(m, lambdas, l1_ratio, pf, groups, tol, gb=gb)
            return solve(m, lambdas, l1_ratio, pf, tol)
        others = [i for i in range(K) if i != f]
        mf = moments(cp.excluding(f), cp.sums[others].sum(axis=0),
                     cp.weight_sums[others].sum(), int(cp.counts[others].sum()), standardize)
        beta, icpt, _ = solve(mf, lambdas, l1_ratio, pf, tol)
        return sse(augmented(cp.gram[f], cp.sums[f], cp.weight_sums[f]), beta, icpt)

    jobs = [None] + (list(range(K)) if do_cv else [])
    workers = max(1, min(len(jobs), n_threads or 8))
    # with several fits at once, the pool has the cores: BLAS on one thread
    with single_blas(workers > 1), ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, jobs))
    beta, icpt_shifted, sweeps = results[0]
    t_solve = time.perf_counter() - t0

    M = augmented(cp.total(), cp.sums.sum(axis=0), cp.weight_sums.sum())
    rss = sse(M, beta, icpt_shifted)
    scaled = beta * m.scale
    if groups is None:
        df = np.array([enet_df(m, scaled[i], lam, l1_ratio, pf)
                       for i, lam in enumerate(lambdas)])
    else:
        df = group_df(m, beta, lambdas, l1_ratio, pf, groups, gb)
    N = cp.n_obs if design.weights_type != "fweights" else float(cp.weight_sums.sum())
    extra = cp.k_fe + (0 if design.fe else 1)
    crit = _criteria(rss, m.W, N, df, k, extra)

    cv_mean = cv_se = cv_folds = None
    if do_cv:
        sse_f = np.array(results[1:])                      # (K, L)
        W_f = cp.weight_sums
        cv_folds = sse_f / W_f[:, None]
        cv_mean = sse_f.sum(axis=0) / W_f.sum()
        share = W_f / W_f.sum()
        cv_se = np.sqrt((share[:, None] * (cv_folds - cv_mean) ** 2).sum(axis=0) / (K - 1))

    intercept = (np.zeros(len(lambdas)) if design.fe
                 else _unshift(beta, icpt_shifted, design.shift))
    return Path(lambdas=lambdas, coef=beta, intercept=intercept, df=df, rss=rss,
                cv_mean=cv_mean, cv_se=cv_se, cv_folds=cv_folds, criteria=crit,
                dropped=dropped,
                timings={"solve_seconds": round(t_solve, 4), "sweeps": int(sweeps)})


def choose(path: Path, penalty) -> tuple[int, str]:
    """The index along the path that `penalty` selects, and a label for it."""
    if isinstance(penalty, (int, float)) and not isinstance(penalty, bool):
        return len(path.lambdas) - 1, "given"
    if penalty == "cv":
        if path.cv_mean is None:
            raise ValueError("penalty='cv' needs n_folds")
        return int(np.argmin(path.cv_mean)), "lambda_min"
    if penalty == "cv_1se":
        if path.cv_mean is None:
            raise ValueError("penalty='cv_1se' needs n_folds")
        i = int(np.argmin(path.cv_mean))
        ok = path.cv_mean <= path.cv_mean[i] + path.cv_se[i]
        return int(np.argmax(ok)), "lambda_1se"
    if penalty in CRITERIA:
        return int(np.argmin(path.criteria[penalty])), penalty
    raise ValueError(f"penalty must be a number, 'cv', 'cv_1se', 'rigorous' or one of "
                     f"{CRITERIA}; got {penalty!r}")
