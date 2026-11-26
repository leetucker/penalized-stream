"""The penalized multinomial logit and ordered logit or probit: a path of
penalties by proximal Newton on logit-stream's streamed passes
(`logit_stream.core`), with no absorbed fixed effect or one.

The objective at a penalty lam is

    -(1/W) sum_i w_i loglik_i + lam * sum_c pf_c sum_l (l1 |b_lc| + (1 - l1)/2 b_lc^2)

over the free coefficients b on the (optionally standardized) covariates'
scale: glmnet's multinomial objective (its ungrouped penalty) and
ordinalNet's for the ordered model (its parallel form).

The coefficients are linked to logit-stream's parameters theta (the
multinomial logit's base-category differences, the ordered model's slopes and
cutpoints) by a fixed linear map, theta = T u:

multinomial
    every penalized covariate has a coefficient for each of the J outcome
    levels (glmnet's symmetric form: the likelihood depends only on their
    differences and the penalty identifies them), theta_{l,c} = u_{l,c} -
    u_{0,c}; the intercepts and the unpenalized covariates keep the base-
    category form (their level 0 is 0), as they are not penalized.
ordered
    the identity: the slopes (penalized) and the cutpoints (not).

A Newton step's quadratic in u is T' I T and T' g, from the pass's
information I and gradient g (the fixed effect profiled out exactly), and the
step minimizes it plus the penalty by the least-squares solver's coordinate
descent (`enet_path`). Otherwise the iteration is the binary path's
(`_logit`): the cross-validation's models move along the path together and
share each read of the rows, and screening (the sequential strong rule, by
covariate) keeps each pass's information to the covariates that can be
active, with the optimality conditions checked on the full gradient. A step
that raises the objective, or for the ordered model puts the cutpoints out of
order, is halved.

The grouped multinomial penalty (glmnet's ``type.multinomial = "grouped"``)
replaces each covariate's sum over levels by the norm of its J coefficients,

    lam * sum_c pf_c (l1 ||u_c|| + (1 - l1)/2 ||u_c||^2)

so that a covariate enters or leaves every level's equation at once. The step
then minimizes the quadratic plus this penalty by block coordinate descent
(`_group_cd`), each covariate's block solved exactly: its J x J block of the
quadratic is not orthonormal, so the update is found from the block's
eigendecomposition and a one-dimensional search for the block's norm. The
penalty is strictly convex in a shift common to the levels, so the grouped
coefficients are unique and sum to zero over the levels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numba as nb
import numpy as np
from hdfe_stream.core.utils import as_lazy

from ._design import parse_model
from ._folds import FOLD, with_folds
from ._logit import LOGIT_OPTIONS, _criteria
from ._solver import enet_solve

MODELS = ("multinomial", "ordered")
# the largest change in a group effect a step starts from (see `_Path.solve`)
MAX_EFFECT_STEP = 5.0
# the steps a model's information serves before it is formed again (see
# `_Path.solve`)
MAX_STALE = 3
# whether the path stops early as glmnet's does (glmnet.control's fdev, devmax
# and mnlam; off: the path has n_lambdas penalties): once the full-sample fit
# explains this share of the null deviance, or its share grows by less than
# this fraction of itself from one penalty to the next, after at least this
# many penalties
STOP_EARLY = False
PATH_DEVIANCE_MAX = 0.999
PATH_DEVIANCE_CHANGE = 1e-5
PATH_MIN_LAMBDAS = 5


def _logit_stream_core():
    try:
        from logit_stream import core
    except ImportError as e:                # pragma: no cover - depends on the install
        raise ImportError(
            "the penalized multinomial and ordered models need logit-stream 0.8.0 or later: "
            "pip install 'penalized-stream[logit]'") from e
    if not hasattr(core, "logit_design"):   # pragma: no cover
        raise ImportError("the penalized multinomial and ordered models need logit-stream "
                          "0.8.0 or later (logit_stream.core.logit_design)")
    return core


@dataclass
class CategoricalModel:
    """A compiled penalized multinomial or ordered model and its stored rows."""

    formula: str
    depvar: str
    kind: str                     # "multinomial" or "ordered"
    link: str
    names: list                   # the covariates (no Intercept)
    unpenalized: list
    fe: list
    fold_by: str | None
    n_folds: int
    ld: Any                       # logit_stream.core.LogitDesign
    exprs: dict
    source: Any
    weights: Any
    weights_type: str
    seed: int = 0


def build(fml, data, *, kind, link="logit", levels=None, unpenalized=None, weights=None,
          weights_type="aweights", n_folds=None, fold_by=None, seed=0,
          options=None) -> CategoricalModel:
    core = _logit_stream_core()
    options = dict(options or {})
    unknown = sorted(set(options) - set(LOGIT_OPTIONS) - {"n_threads"})
    if unknown:
        raise TypeError(f"unknown options: {unknown}")
    what = "multinomial logit" if kind == "multinomial" else f"ordered {link}"
    lf = as_lazy(data)
    spec, yname, names, unpen, fe, exprs = parse_model(fml, unpenalized, lf)
    if len(fe) > 1:
        raise ValueError(f"the penalized {what} absorbs at most one fixed effect (got {fe}); "
                         "put small dimensions in as i(var)")
    if FOLD in lf.collect_schema():
        raise ValueError(f"the data already has a column named {FOLD!r}")
    split_by = None
    if n_folds is not None:
        if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2, or None")
        fold_by = fold_by or "rows"
        if fe and fold_by in fe:
            raise ValueError(f"fold_by={fold_by!r}: the folds cannot be made of the fixed "
                             "effect's groups, whose held-out rows would have no estimated "
                             "effect; use rows or another column")
        cols = None if fold_by == "rows" else [c.strip() for c in fold_by.split("^")]
        if cols:
            missing = [c for c in cols if c not in lf.collect_schema()]
            if missing:
                raise ValueError(f"fold_by: columns {missing} not found in the data")
        lf = with_folds(lf, n_folds, seed, cols)
        split_by = FOLD
    rhs = spec.rhs
    if isinstance(unpenalized, str) and unpenalized.strip():
        rhs = f"{rhs} + {unpenalized}"
    joint = f"{spec.dep} ~ {rhs}" + (f" | {spec.fe}" if spec.fe else "")
    opts = {k: v for k, v in options.items() if k in LOGIT_OPTIONS}
    opts.setdefault("verbose", False)
    ld = core.logit_design(joint, lf, model=kind, link=link, levels=levels, weights=weights,
                           weights_type=weights_type, split_by=split_by,
                           n_splits=n_folds if split_by else None, **opts)
    covs = [c for c in ld.covariates if c != "Intercept"]
    missing = [nm for nm in names if nm not in covs]
    if missing or len(covs) != len(names):
        ld.cleanup()
        raise ValueError(f"the compiled covariates differ: {missing or covs}")
    return CategoricalModel(formula=fml, depvar=yname, kind=kind, link=link, names=covs,
                            unpenalized=unpen, fe=list(fe),
                            fold_by=fold_by if n_folds is not None else None,
                            n_folds=n_folds or 1, ld=ld, exprs=exprs, source=data,
                            weights=weights, weights_type=weights_type, seed=seed)


# --------------------------------------------------------------------------
# the free coefficients u and their map to logit-stream's parameters theta
# --------------------------------------------------------------------------

class _Layout:
    """u (U free coefficients) <-> theta (P parameters): theta = T u.

    `col[u]` is the design column of coordinate u (-1 for a cutpoint),
    `level[u]` its outcome level (the multinomial logit; -1 otherwise),
    `sym[u]` whether it is a symmetric (penalized) coordinate."""

    def __init__(self, ld, pf_cols):
        from scipy import sparse

        k = len(ld.covariates)
        P = ld.n_params
        pc = np.asarray(ld.parameter_columns)
        self.multinomial = ld.model == "multinomial"
        self.k, self.P = k, P
        self.intercept = (ld.covariates.index("Intercept")
                          if "Intercept" in ld.covariates else None)
        rows, cols, vals = [], [], []
        col, level, sym = [], [], []
        if self.multinomial:
            J = len(ld.levels)
            self.J = J
            for c in range(k):
                penal = c != self.intercept and pf_cols[c] > 0
                for lv in range(0 if penal else 1, J):
                    u = len(col)
                    col.append(c)
                    level.append(lv)
                    sym.append(penal)
                    if lv == 0:
                        for e in range(J - 1):
                            rows.append(e * k + c)
                            cols.append(u)
                            vals.append(-1.0)
                    else:
                        rows.append((lv - 1) * k + c)
                        cols.append(u)
                        vals.append(1.0)
        else:
            self.J = len(ld.levels)
            for p in range(P):
                col.append(int(pc[p]))
                level.append(-1)
                sym.append(False)
                rows.append(p)
                cols.append(p)
                vals.append(1.0)
        self.col = np.asarray(col, dtype=np.int64)
        self.level = np.asarray(level, dtype=np.int64)
        self.sym = np.asarray(sym, dtype=bool)
        self.U = len(col)
        self.T = sparse.csr_matrix((vals, (rows, cols)), shape=(P, self.U))
        self.Tt = self.T.T.tocsr()

    def theta(self, u):
        """(M, U) or (U,) -> (M, P) or (P,)."""
        u = np.asarray(u, dtype=np.float64)
        return (self.T @ u.T).T

    def grad(self, g):
        """d/du of a function of theta, from its gradient in theta (P,)."""
        return self.Tt @ np.asarray(g, dtype=np.float64)

    def coords(self, cols):
        """The coordinates of the design columns `cols` (with the
        multinomial logit's intercept, and the cutpoints)."""
        cols = np.asarray(sorted(cols), dtype=np.int64)
        ok = np.isin(self.col, cols) | (self.col < 0)
        if self.intercept is not None:
            ok |= self.col == self.intercept
        return np.flatnonzero(ok)

    def block(self, params, coords):
        """T restricted to the parameters `params` and the coordinates `coords` (sparse)."""
        return self.T[params][:, coords].tocsr()

    def from_theta(self, theta):
        """u for a theta whose penalized (symmetric) covariates are zero:
        the base-category coordinates take theta's values."""
        u = np.zeros(self.U)
        if not self.multinomial:
            return np.asarray(theta, dtype=np.float64).copy()
        for i in range(self.U):
            if self.level[i] >= 1:
                u[i] = theta[(self.level[i] - 1) * self.k + self.col[i]]
        return u


# --------------------------------------------------------------------------
# block coordinate descent for the grouped penalty
# --------------------------------------------------------------------------

@nb.njit(cache=True, nogil=True)
def _block_norm(rt, d, ridge, a, upper):
    """t > 0 with ||b(t)|| = t, b_i(t) = rt_i / (d_i + ridge + a / t): the
    norm of the block's minimizer (bisection; ||b(t)|| - t is decreasing)."""
    lo, hi = 0.0, upper
    for _ in range(200):
        t = 0.5 * (lo + hi)
        q = 0.0
        for i in range(rt.shape[0]):
            den = d[i] + ridge + a / t
            q += (rt[i] / den) ** 2
        if np.sqrt(q) > t:
            lo = t
        else:
            hi = t
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


@nb.njit(cache=True, nogil=True)
def _group_cd(C, c, b0, starts, pf, lam, l1, Q, D, tol, max_sweeps):
    """min_b 1/2 b'Cb - c'b + lam sum_g pf_g (l1 ||b_g|| + (1 - l1)/2 ||b_g||^2)
    by exact block updates, the blocks contiguous (`starts`); a block with
    pf_g = 0 is unpenalized (solved by its eigendecomposition, Q[g], D[g]).
    Converges when every C_jj d_j^2 is below `tol`."""
    n = C.shape[0]
    ng = starts.shape[0] - 1
    b = b0.copy()
    grad = c - C @ b
    for _ in range(max_sweeps):
        dmax = 0.0
        for gi in range(ng):
            lo, hi = starts[gi], starts[gi + 1]
            m = hi - lo
            r = np.empty(m)
            for i in range(m):
                acc = grad[lo + i]
                for j in range(m):
                    acc += C[lo + i, lo + j] * b[lo + j]
                r[i] = acc
            q = Q[gi, :m, :m]
            d = D[gi, :m]
            rt = q.T @ r
            new = np.zeros(m)
            if pf[gi] == 0.0:
                for i in range(m):
                    if d[i] > 1e-12 * (1.0 + abs(d[m - 1])):
                        new += q[:, i] * (rt[i] / d[i])
            else:
                a = lam * l1 * pf[gi]
                ridge = lam * (1.0 - l1) * pf[gi]
                rn = np.sqrt(np.sum(r * r))
                if rn > a:
                    # drop the directions the block cannot move in (a common
                    # shift of the levels, whose gradient is zero)
                    dmin = 1e300
                    for i in range(m):
                        if d[i] + ridge > 1e-12 * (1.0 + abs(d[m - 1])) and d[i] + ridge < dmin:
                            dmin = d[i] + ridge
                    t = _block_norm(rt, d, ridge, a, rn / dmin + 1e-300)
                    for i in range(m):
                        den = d[i] + ridge + a / t
                        if d[i] + ridge > 1e-12 * (1.0 + abs(d[m - 1])):
                            new += q[:, i] * (rt[i] / den)
            for i in range(m):
                delta = new[i] - b[lo + i]
                if delta != 0.0:
                    for j in range(n):
                        grad[j] -= C[j, lo + i] * delta
                    b[lo + i] = new[i]
                    v = C[lo + i, lo + i] * delta * delta
                    if v > dmax:
                        dmax = v
        if dmax < tol:
            break
    return b


def _group_step(Cs, gs, bs, groups, pf_g, lam, l1, tol):
    """The grouped penalty's step: the coordinates ordered by group (`groups`,
    one id per coordinate), solved by `_group_cd`; returns the new values in
    the coordinates' own order."""
    order = np.argsort(groups, kind="stable")
    gid = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(gid)].astype(np.int64)
    ng = len(starts) - 1
    C = np.ascontiguousarray(Cs[np.ix_(order, order)])
    width = int(np.max(np.diff(starts)))
    Q = np.zeros((ng, width, width))
    D = np.zeros((ng, width))
    pfs = np.zeros(ng)
    for i in range(ng):
        lo, hi = starts[i], starts[i + 1]
        d, q = np.linalg.eigh(C[lo:hi, lo:hi])
        D[i, :hi - lo] = np.maximum(d, 0.0)
        Q[i, :hi - lo, :hi - lo] = q
        pfs[i] = pf_g[gid[lo]]
    b0 = np.ascontiguousarray(bs[order])
    new = _group_cd(C, np.ascontiguousarray(C @ b0 + gs[order]), b0, starts, pfs, lam, l1, Q,
                    D, tol, 100_000)
    out = np.empty_like(new)
    out[order] = new
    return out


# --------------------------------------------------------------------------
# the path
# --------------------------------------------------------------------------

@dataclass
class CategoricalPath:
    lambdas: np.ndarray
    u: np.ndarray                 # (L, U), the coefficients on the covariates' own scale
    effects: Any                  # (G, m) at the last penalty, or None without a fixed effect
    df: np.ndarray
    deviance: np.ndarray          # (L,) -2 log-likelihood of the full-sample fit
    cv_mean: np.ndarray | None
    cv_se: np.ndarray | None
    cv_folds: np.ndarray | None
    criteria: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    effects_path: Any = None      # (L, G, m)
    layout: Any = None
    scale: np.ndarray | None = None
    timings: dict = field(default_factory=dict)


def _psd(C):
    """C, or with its negative eigenvalues set to zero if it has any. The
    information with a fixed effect profiled out is positive semidefinite,
    but profiling out many groups of a few rows each subtracts nearly equal
    terms, and for a column the groups all but determine, rounding can leave
    a direction of slightly negative curvature, along which the step's
    quadratic has no minimum."""
    d = np.diag(C)
    scale = float(np.max(d, initial=0.0))
    try:
        np.linalg.cholesky(C + (1e-12 * scale + 1e-300) * np.eye(len(C)))
        return C
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        return (V * np.maximum(w, 0.0)) @ V.T


class _Path:
    """The state of the models along the path (see the module docstring)."""

    def __init__(self, model: CategoricalModel, layout: _Layout, *, pf, l1_ratio, standardize,
                 tol, cv, max_outer, grouped=False):
        ld = model.ld
        self.ld, self.lay, self.l1 = ld, layout, float(l1_ratio)
        self.grouped = bool(grouped)
        self.tol, self.inner_tol, self.max_outer = tol, tol * 1e-3, max_outer
        self.pf_cols = np.asarray(pf, float)
        S = ld.n_splits
        K = model.n_folds if cv and S > 1 else 0
        self.K = K
        self.models = np.array([np.ones(S, bool)] + [np.arange(S) != f for f in range(K)])
        M = len(self.models)
        self.fe = ld.fe is not None
        counts = ld.outcome_counts                               # (S, G, J)
        U = layout.U
        self.u = np.zeros((M, U))
        self.a = None
        if self.fe:
            self.a = np.zeros((M, ld.n_groups, 1 if ld.model == "ordered" else len(ld.levels)))
        for m in range(M):
            th, A = ld.start(np.flatnonzero(self.models[m]))
            self.u[m] = layout.from_theta(th)
            if self.fe:
                if ld.model == "multinomial" and m >= 1:
                    # a level the training rows of a group never have, but its
                    # held-out rows do, would give those rows probability zero:
                    # leave the group out of this fold's model
                    held = counts[m - 1] > 0                       # (G, J)
                    bad = (np.isneginf(A) & held).any(axis=1)
                    A[bad] = np.nan
                self.a[m] = A
        # each model's weight over the rows it includes
        split_w = counts.sum(axis=2)                              # (S, G)
        if self.fe:
            inc = np.isfinite(self.a).any(axis=2) & ~np.isnan(self.a).any(axis=2)   # (M, G)
        else:
            inc = np.ones((M, 1), bool)
        self.included = inc
        self.W = np.array([(split_w[self.models[m]] * inc[m]).sum() for m in range(M)])
        # standardization: each column's standard deviation over the model's rows
        k = layout.k
        sw = split_w.sum(axis=1)                                  # (S,)
        sel = self.models.astype(float)
        Wm = sel @ sw
        if standardize:
            mean = sel @ ld.x_sums / Wm[:, None]
            var = sel @ ld.x_squares / Wm[:, None] - mean ** 2
            sd = np.sqrt(np.maximum(var, 0.0))
            sd_ok = (sd > 1e-12 * (1.0 + np.abs(mean))).all(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
        else:
            sd = np.ones((M, k))
            sd_ok = np.ones(k, bool)
        if layout.intercept is not None:
            sd[:, layout.intercept] = 1.0
            sd_ok[layout.intercept] = True
        self.sd_cols, self.sd_ok = sd, sd_ok
        cu = np.where(layout.col >= 0, layout.col, 0)
        self.s = np.where(layout.col[None, :] >= 0, sd[:, cu], 1.0)          # (M, U)
        # the intercept's and the unpenalized covariates' factors are zero
        self.pf = np.where(layout.col >= 0, self.pf_cols[cu], 0.0)
        self.cur = [None] * M         # (NewtonMoments, index, None): the gradient at the point
        self.info = [None] * M        # (NewtonMoments, index, columns): the information used
        self.n_stale = [0] * M        # the steps it has served
        self.need = [False] * M       # form it again before the next step
        self.passes = 0

    # ------------------------------------------------------------ pieces
    def _pass(self, ms, U_, A, cols, information=True):
        self.passes += 1
        return self.ld.newton_pass(self.lay.theta(U_), A, models=self.models[ms],
                                   columns=cols, information=information)

    def _ll(self, mom, i, m):
        return float(mom.loglik[i][self.models[m]].sum())

    def _penalty(self, m, u, lam):
        if lam == 0.0:
            return 0.0
        z = u * self.s[m]
        if self.grouped:
            pen = self.pf > 0
            sq = np.bincount(self.lay.col[pen], weights=z[pen] ** 2, minlength=self.lay.k)
            return lam * float(np.sum(self.pf_cols * (self.l1 * np.sqrt(sq)
                                                      + (1.0 - self.l1) / 2.0 * sq)))
        return lam * float(np.sum(self.pf * (self.l1 * np.abs(z) + (1.0 - self.l1) / 2.0 * z * z)))

    def column_scores(self, m):
        """The grouped penalty's scores: each design column's norm of its
        coordinates' standardized gradient (k,)."""
        g = self.scores(m)
        pen = self.pf > 0
        return np.sqrt(np.bincount(self.lay.col[pen], weights=g[pen] ** 2,
                                   minlength=self.lay.k))

    def objective(self, m, lam, mom=None, i=None, u=None):
        if mom is None:
            mom, i, _ = self.cur[m]
        u = self.u[m] if u is None else u
        ll = self._ll(mom, i, m)
        if not np.isfinite(ll):
            return np.inf
        return -ll / self.W[m] + self._penalty(m, u, lam)

    def _effects(self, ms, A=None):
        if not self.fe:
            return None
        return self.a[ms] if A is None else A

    def step(self, m, lam, cols):
        """The penalized Newton step of model m on the columns `cols` (the
        others held): (du over all coordinates, da, criterion)."""
        mom, i, _ = self.info[m]
        gsrc = self.cur[m][:2]
        params = np.asarray(mom.parameters)
        E = self.lay.coords(cols)
        Tb = self.lay.block(params, E)                           # (|params|, |E|), sparse
        C, g = mom.profiled(i, gradient=gsrc)
        Cu, gu = np.asarray(Tb.T @ (Tb.T @ C).T), Tb.T @ g
        s = self.s[m, E]
        W = self.W[m]
        Cs = Cu / np.outer(s, s) / W
        if self.fe:
            Cs = _psd(Cs)
        gs = gu / s / W
        bs = self.u[m, E] * s
        if self.grouped:
            # the intercept, the cutpoints and an unpenalized column are blocks
            # of their own, unpenalized
            col = self.lay.col[E]
            new = _group_step(Cs, gs, bs, np.where(col >= 0, col, self.lay.k), np.r_[
                np.where(self.usable_cols, self.pf_cols, 0.0), 0.0], lam, self.l1,
                self.inner_tol)
        else:
            usable = np.ones(len(E), np.bool_)
            new = enet_solve(np.ascontiguousarray(Cs), Cs @ bs + gs, bs, float(lam), self.l1,
                             np.ascontiguousarray(self.pf[E]), usable, self.inner_tol,
                             1_000_000)[0]
        du = np.zeros(self.lay.U)
        du[E] = (new - bs) / s
        da = None
        crit = float(np.max(np.diag(Cs) * (new - bs) ** 2, initial=0.0))
        if self.fe:
            da = mom.effects_step(Tb @ du[E], i, gradient=gsrc)
            da = np.where(np.isfinite(self.a[m]), da, 0.0)
            D = np.einsum("gjj->gj", mom.effects_information[i]) / W
            crit = max(crit, float(np.max(D * da ** 2, initial=0.0)))
        return du, da, crit

    def refresh(self, ms, cols, information=True):
        """A pass at the current points of models `ms`."""
        if not ms:
            return
        mom = self._pass(ms, self.u[ms], self._effects(ms), cols, information)
        for i, m in enumerate(ms):
            self.cur[m] = (mom, i, None)
            if information:
                self.info[m] = (mom, i, frozenset(int(c) for c in cols))
                self.n_stale[m] = 0
                self.need[m] = False

    def _feasible(self, U_):
        if self.ld.model != "ordered":
            return True
        return self.ld.feasible(self.lay.theta(U_))

    def _stale(self, m, want):
        return (self.info[m] is None or not want <= self.info[m][2] or self.need[m]
                or self.n_stale[m] >= MAX_STALE)

    def _steps(self, ms, lam, cols):
        """The steps of models `ms`: independent, one thread each (the solver
        releases the GIL, as do the matrix products)."""
        n_workers = min(len(ms), max(1, nb.get_num_threads()))
        if n_workers <= 1:
            return [self.step(m, lam, cols) for m in ms]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(n_workers) as ex:
            return list(ex.map(lambda m: self.step(m, lam, cols), ms))

    def solve(self, lam, cols, ms):
        """Models `ms` to convergence at `lam` on the design columns `cols`.

        A step is the Newton step from the model's last information and the
        gradient at its current point. The information, which changes little
        from step to step (and from penalty to penalty, from the warm
        starts), is formed again only when the columns grow, after a step that
        had to be shortened, or after MAX_STALE steps; the line search's
        passes are without it, which costs far less (the gradient's sums
        against the information's). The solution is the same: convergence and
        the optimality conditions are the gradient's."""
        cols = np.asarray(sorted(cols), dtype=np.int64)
        want = frozenset(int(c) for c in cols)
        todo = list(ms)
        outer = dict.fromkeys(ms, 0)
        while todo:
            self.refresh([m for m in todo if self._stale(m, want)], cols)
            plan = {}
            for m, (du, da, crit) in zip(todo, self._steps(todo, lam, cols), strict=True):
                # a trust region for the group effects: a group of a few rows far
                # in the tail of the distribution has almost no information,
                # and its Newton step can be enormous; start where no effect
                # moves by more than MAX_EFFECT_STEP (the direction is kept)
                t0 = 1.0
                if da is not None:
                    big = float(np.max(np.abs(da), initial=0.0))
                    if big > MAX_EFFECT_STEP:
                        t0 = MAX_EFFECT_STEP / big
                plan[m] = [du, da, crit, t0, self.objective(m, lam), t0]
            pending = list(todo)
            done = []
            while pending:
                # halve a step that puts the ordered model's cutpoints out of order
                for m in pending:
                    while (plan[m][3] > 2.0 ** -30
                           and not self._feasible(self.u[m] + plan[m][3] * plan[m][0])):
                        plan[m][3] /= 2.0
                U_ = np.array([self.u[m] + plan[m][3] * plan[m][0] for m in pending])
                A = (np.array([self.a[m] + plan[m][3] * plan[m][1] for m in pending])
                     if self.fe else None)
                mom = self._pass(pending, U_, A, cols, information=False)
                nxt = []
                for i, m in enumerate(pending):
                    obj = self.objective(m, lam, mom, i, U_[i])
                    t = plan[m][3]
                    # the halvings since the step's start (the convergence tests
                    # are of the full step, crit, halved; a trust region's
                    # shorter start is not convergence)
                    h = t / plan[m][5]
                    if not np.isfinite(obj):
                        # a row at probability zero: always a shorter step
                        if h < 2.0 ** -30:
                            raise FloatingPointError(
                                "the penalized fit reached only points that give some row "
                                "probability zero")
                        plan[m][3] = t / 2.0
                        nxt.append(m)
                    elif (obj <= plan[m][4] + 1e-12 * (1.0 + abs(plan[m][4]))
                            or (plan[m][2] * h * h < self.tol and plan[m][5] == 1.0)
                            or h < 2.0 ** -10):
                        self.u[m] = U_[i]
                        if self.fe:
                            self.a[m] = A[i]
                        self.cur[m] = (mom, i, None)
                        self.n_stale[m] += 1
                        if h < 1.0 or plan[m][5] < 1.0:
                            self.need[m] = True
                        outer[m] += 1
                        if ((plan[m][2] * h * h < self.tol and plan[m][5] == 1.0)
                                or outer[m] >= self.max_outer):
                            done.append(m)
                    else:
                        plan[m][3] = t / 2.0
                        nxt.append(m)
                pending = nxt
            todo = [m for m in todo if m not in done]
        return {m: outer[m] for m in ms}

    def split_loglik(self, m):
        """Model m's log-likelihood on each split (S,), at its point."""
        mom, i, _ = self.cur[m]
        return mom.loglik[i]

    def df_information(self, cols):
        """(NewtonMoments, index) with the full-sample model's information
        over `cols` (the elastic net's degrees of freedom)."""
        return self.info[0][:2]

    def scores(self, m):
        """|d objective / d u| per standardized coordinate, at model m's point."""
        mom, i, _ = self.cur[m]
        return np.abs(self.lay.grad(mom.gradient[i])) / self.s[m] / self.W[m]

    def violations(self, lam, cols, m):
        """Design columns outside `cols` with a coordinate whose gradient
        breaks the optimality conditions at zero."""
        if self.grouped:
            gc = self.column_scores(m)
            out = np.zeros(self.lay.k, bool)
            out[list(set(range(self.lay.k)) - set(int(c) for c in cols))] = True
            return np.flatnonzero(out & self.usable_cols & (self.pf_cols > 0)
                                  & (gc > lam * self.l1 * self.pf_cols * (1 + 1e-6)))
        g = self.scores(m)
        bad = (~np.isin(self.lay.col, list(cols)) & (self.pf > 0) & self.usable_u
               & (g > lam * self.l1 * self.pf * (1 + 1e-6)))
        return np.unique(self.lay.col[bad])


class _InMemoryPath(_Path):
    """The path's state with the rows held in memory (`_inmemory`): each
    penalty's solve and the gradients by coordinate descent over the rows;
    the streamed passes only for the setup (the columns with variation)
    and the elastic net's degrees of freedom."""

    def __init__(self, model, layout, **kw):
        from . import _inmemory as im
        super().__init__(model, layout, **kw)
        if layout.multinomial is False:
            raise NotImplementedError("the in-memory solver is the multinomial logit's here")
        self.im = im
        self.rows = im.Rows(self.ld)
        k, J = layout.k, layout.J
        self.free = np.zeros((k, J), np.bool_)
        self.free[layout.col, layout.level] = True
        self.sym_cols = np.zeros(k, np.bool_)
        self.sym_cols[layout.col[layout.sym]] = True
        self._grad = [None] * len(self.models)
        self._ll = [None] * len(self.models)
        # one tolerance for the outer and inner iterations (an inexact Newton
        # method; see `_inmemory`): measured, the extrapolation, not a tight
        # inner solve, is what makes the tail fast
        self.inner_tol = self.tol
        # its iterations are cheap (most reuse the curvature, with about one
        # sweep each), and on a tight tolerance it takes more of them
        self.max_outer = 20 * self.max_outer

    # the state as the kernels take it
    def _B(self, m):
        B = np.zeros((self.lay.k, self.lay.J))
        B[self.lay.col, self.lay.level] = self.u[m]
        return B

    def _weights(self, m):
        r = self.rows
        w = r.w * self.models[m][r.split]
        if self.fe:
            w = w * self.included[m][r.f]
        return np.ascontiguousarray(w)

    def _effects_array(self, m):
        if self.fe:
            return np.ascontiguousarray(self.a[m])
        return np.zeros((1, self.lay.J))

    def _update(self, m):
        r = self.rows
        B, A = self._B(m), self._effects_array(m)
        grad, p = self.im._mnl_scores(r.indptr, r.indices, r.values, r.y, self._weights(m),
                                      r.f, self.fe, B, A, self.ld.n_splits, r.split)
        include = (self.included[m][r.f] if self.fe else np.ones(r.n, np.bool_))
        self._ll[m] = self.im._split_loglik(p, r.y, r.w, r.split, self.ld.n_splits, include)
        self._grad[m] = grad[self.lay.col, self.lay.level]

    def refresh(self, ms, cols, information=True):
        for m in ms:
            self._update(m)
        if information:
            # the information (the setup's): the streamed pass's
            super().refresh(ms, cols, information=True)

    def split_loglik(self, m):
        if self._ll[m] is None:
            self._update(m)
        return self._ll[m]

    def scores(self, m):
        if self._grad[m] is None:
            self._update(m)
        return np.abs(self._grad[m]) / self.s[m] / self.W[m]

    def df_information(self, cols):
        super().refresh([0], np.asarray(sorted(cols), dtype=np.int64), information=True)
        return self.info[0][:2]

    def solve(self, lam, cols, ms):
        r = self.rows
        pen = self.usable_cols & (self.pf_cols > 0)
        cols_arr = np.asarray(sorted(int(c) for c in cols), dtype=np.int64)
        pf = np.ascontiguousarray(self.pf_cols)
        ic = -1 if self.lay.intercept is None else int(self.lay.intercept)

        def one(m):
            B, A = self._B(m), self._effects_array(m)
            o, sw = self.im._mnl_solve(
                r.indptr, r.indices, r.values, r.y, self._weights(m), r.f, r.gptr, r.grows,
                self.fe, B, A, self.free, pen, self.sym_cols,
                np.ascontiguousarray(self.sd_cols[m]), pf, cols_arr, float(lam), self.l1,
                self.grouped, float(self.W[m]), self.tol, self.inner_tol, self.max_outer, ic)
            self.u[m] = B[self.lay.col, self.lay.level]
            if self.fe:
                self.a[m] = A
            self._update(m)
            return int(o), int(sw)

        # the models (the full sample's and each fold's) are independent: one
        # thread each (the kernels release the GIL)
        n_workers = min(len(ms), max(1, nb.get_num_threads()))
        if n_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(n_workers) as ex:
                res = list(ex.map(one, ms))
        else:
            res = [one(m) for m in ms]
        outer = {}
        for m, (o, sw) in zip(ms, res, strict=True):
            outer[m] = o
            self.inner_sweeps = getattr(self, "inner_sweeps", 0) + sw
            self.solves = getattr(self, "solves", 0) + 1
            self.outer_total = getattr(self, "outer_total", 0) + o
        return outer


def fit_path(model: CategoricalModel, *, l1_ratio, penalty, n_lambdas, lambda_min_ratio,
             standardize, tol, cv=True, max_outer=50, keep_effects_path=False,
             grouped=False, solver="streaming") -> CategoricalPath:
    """The path (or the warm-start path to a given value), with
    cross-validation over the folds when `cv`, and information criteria."""
    from ._fit import penalty_factors

    t0 = time.perf_counter()
    ld = model.ld
    k = len(ld.covariates)
    cnames = list(ld.covariates)
    pf_cols = np.zeros(k)
    pf_named = penalty_factors(model.names, model.unpenalized)
    for nm, v in zip(model.names, pf_named, strict=True):
        pf_cols[cnames.index(nm)] = v
    lay = _Layout(ld, pf_cols)
    if grouped and ld.model != "multinomial":
        raise ValueError("grouped=True is the multinomial logit's (a covariate's coefficients "
                         "for every level together)")
    engine = _InMemoryPath if solver == "in_memory" else _Path
    st = engine(model, lay, pf=pf_cols, l1_ratio=l1_ratio, standardize=standardize, tol=tol,
                cv=cv, max_outer=max_outer, grouped=grouped)
    M = len(st.models)
    allc = np.arange(k)
    # the null fit's information for every column, once (model 0), for which
    # have variation left (after the fixed effect); the other models'
    # gradients only
    st.refresh([0], allc)
    if M > 1:
        st.refresh(list(range(1, M)), allc, information=False)
    mom0, i0, _ = st.info[0]
    C0, _ = mom0.profiled(i0)
    params0 = np.asarray(mom0.parameters)
    pc = np.asarray(ld.parameter_columns)[params0]
    Hd = np.diag(mom0.information[i0])
    ok_p = (np.diag(C0) > 1e-9 * np.maximum(Hd, 1e-300)) & (Hd > 0)
    usable = np.zeros(k, bool)
    for c in range(k):
        sel = pc == c
        usable[c] = bool(sel.any() and ok_p[sel].all())
    if lay.intercept is not None:
        usable[lay.intercept] = True
    usable &= st.sd_ok
    dropped = [nm for nm in cnames if nm != "Intercept" and not usable[cnames.index(nm)]]
    st.usable_cols = usable
    st.usable_u = np.where(lay.col >= 0, usable[np.where(lay.col >= 0, lay.col, 0)], True)
    st.pf = np.where(st.usable_u, st.pf, 0.0)
    pen_cols = usable & (pf_cols > 0)
    base = [lay.intercept] if lay.intercept is not None else []
    unpen = [c for c in range(k) if usable[c] and c not in base and pf_cols[c] == 0.0]
    # the null fit: the unpenalized covariates and the location parameters (the
    # ordered model's group effects have no closed form, unlike the start's
    # other values, which this leaves where they are)
    if unpen or (st.fe and ld.model == "ordered"):
        st.solve(0.0, unpen + base, list(range(M)))
    pen = st.usable_u & (st.pf > 0)
    if not pen.any():
        raise ValueError("there is no penalized covariate with variation")
    null_dev = -2.0 * float(st.split_loglik(0).sum())
    tops = []
    for m in range(M):
        if st.cur[m] is None:
            st.refresh([m], allc, information=False)
        if grouped:
            gc = st.column_scores(m)
            tops.append(float(np.max(gc[pen_cols] / pf_cols[pen_cols])) / max(l1_ratio, 1e-3))
        else:
            gm = st.scores(m)
            tops.append(float(np.max(gm[pen] / st.pf[pen])) / max(l1_ratio, 1e-3))
    top = tops[0]
    if isinstance(penalty, (int, float)) and not isinstance(penalty, bool):
        if penalty < 0:
            raise ValueError("a penalty value must be nonnegative")
        if penalty >= top:
            lambdas = np.array([float(penalty)])
        else:
            lambdas = np.geomspace(top, max(float(penalty), top * 1e-12), 20)
            lambdas[-1] = float(penalty)
    else:
        n_pen = int(pen.sum())
        ratio = lambda_min_ratio if lambda_min_ratio is not None else (
            1e-4 if ld.n_obs > n_pen else 1e-2)
        lambdas = top * np.geomspace(1.0, ratio, n_lambdas)
    early_stop = STOP_EARLY and not (isinstance(penalty, (int, float))
                                     and not isinstance(penalty, bool))
    L = len(lambdas)
    U = lay.U
    upath = np.zeros((L, U))
    eff = (np.zeros((L, *st.a.shape[1:])) if st.fe and keep_effects_path else None)
    ll = np.zeros((L, M, ld.n_splits))
    df = np.zeros(L)
    ever = np.zeros(k, bool)
    prev = top
    steps = []
    for li, lam in enumerate(lambdas):
        # the strong rule, over every model, by column
        cand = np.zeros(k, bool)
        if grouped:
            for m in range(M):
                cand |= pen_cols & (st.column_scores(m) >= st.l1 * pf_cols * (2 * lam - prev))
        else:
            strong = np.zeros(U, bool)
            for m in range(M):
                strong |= st.scores(m) >= st.l1 * st.pf * (2 * lam - prev)
            cand[np.unique(lay.col[strong & pen])] = True
        nz = (st.u != 0).any(axis=0) & (lay.col >= 0)
        cand[np.unique(lay.col[nz])] = True
        cols = set(np.flatnonzero(usable & (cand | ever | (pf_cols == 0))).tolist())
        cols |= set(base)
        if not (cols - set(base)):
            if grouped:
                cols.add(int(np.argmax(np.where(pen_cols, st.column_scores(0), -1.0))))
            else:
                g0 = np.where(pen, st.scores(0), -1.0)
                cols.add(int(lay.col[int(np.argmax(g0))]))
        ms = [m for m in range(M) if lam < tops[m] * (1 - 1e-12)]
        n_out = 0
        while ms:
            outer = st.solve(lam, cols, ms)
            n_out += sum(outer.values())
            bad = {m: st.violations(lam, cols, m) for m in ms}
            add = set().union(*[set(v.tolist()) for v in bad.values()])
            if not add:
                break
            cols |= add
            ms = [m for m in ms if len(bad[m])]
        steps.append(n_out)
        prev = lam
        nzc = (st.u != 0).any(axis=0) & (lay.col >= 0)
        ever[np.unique(lay.col[nzc])] = True
        upath[li] = st.u[0]
        if eff is not None:
            eff[li] = st.a[0]
        for m in range(M):
            ll[li, m] = st.split_loglik(m)
        df[li] = _df(st, lay, lam, l1_ratio, grouped)
        if early_stop and null_dev > 0:
            share = 1.0 - (-2.0 * ll[li, 0].sum()) / null_dev
            before = 1.0 - (-2.0 * ll[li - 1, 0].sum()) / null_dev if li else 0.0
            if li + 1 >= PATH_MIN_LAMBDAS and (share >= PATH_DEVIANCE_MAX
                                               or share - before < PATH_DEVIANCE_CHANGE * share):
                L = li + 1
                lambdas, upath, ll, df = lambdas[:L], upath[:L], ll[:L], df[:L]
                if eff is not None:
                    eff = eff[:L]
                break
    effects = st.a[0].copy() if st.fe else None
    m2ll = -2.0 * ll[:, 0].sum(axis=1)
    N = ld.n_obs if model.weights_type != "fweights" else ld.weight_sum
    crit = _criteria(m2ll, N, df, int(pen_cols.sum()) if grouped else int(pen.sum()),
                     _extra(st, lay))
    cv_mean = cv_se = cv_folds = None
    if st.K:
        K = st.K
        split_w = ld.outcome_counts.sum(axis=2)                          # (S, G)
        dev_f = np.array([-2.0 * ll[:, f + 1, f] for f in range(K)])     # (K, L)
        W_f = np.array([float((split_w[f] * st.included[f + 1]).sum()) for f in range(K)])
        W_f = np.repeat(W_f[:, None], L, axis=1)
        cv_folds = dev_f / W_f
        cv_mean = dev_f.sum(axis=0) / W_f.sum(axis=0)
        share = W_f / W_f.sum(axis=0)
        cv_se = np.sqrt((share * (cv_folds - cv_mean) ** 2).sum(axis=0) / (K - 1))
    return CategoricalPath(lambdas=lambdas, u=upath, effects=effects, df=df, deviance=m2ll,
                           cv_mean=cv_mean, cv_se=cv_se, cv_folds=cv_folds, criteria=crit,
                           dropped=dropped, effects_path=eff, layout=lay, scale=st.sd_cols[0],
                           timings={"solve_seconds": round(time.perf_counter() - t0, 4),
                                    "passes": st.passes, "outer_steps": steps, "models": M})


def _df(st, lay, lam, l1_ratio, grouped=False):
    """Degrees of freedom of the full-sample fit: the identified parameters
    of the active coefficients (a multinomial covariate with n nonzero
    levels has min(n, J - 1); with the grouped penalty, a selected covariate
    has J - 1), with the ridge part's shrinkage for the elastic net."""
    u = st.u[0]
    act = np.flatnonzero((u != 0) & (lay.col >= 0)
                         & ((lay.col != lay.intercept) if lay.intercept is not None else True))
    if not len(act):
        return 0.0
    if l1_ratio >= 1.0:
        if not lay.multinomial:
            return float(len(act))
        total = 0
        for c in np.unique(lay.col[act]):
            n = int(np.sum(lay.col[act] == c))
            total += min(n, lay.J - 1) if lay.sym[act][lay.col[act] == c].any() else n
        return float(total)
    mom, i = st.df_information(np.unique(lay.col[act]))
    params = np.asarray(mom.parameters)
    E = np.intersect1d(lay.coords(np.unique(lay.col[act])), act)
    Tb = lay.block(params, E)
    C, _ = mom.profiled(i)
    s = st.s[0, E]
    Ca = np.asarray(Tb.T @ (Tb.T @ C).T) / np.outer(s, s) / st.W[0]
    R = lam * (1 - l1_ratio) * np.diag(st.pf[E])
    return float(np.trace(np.linalg.lstsq(Ca + R, Ca, rcond=None)[0]))


def _extra(st, lay):
    """The unpenalized location parameters: the intercepts (J - 1) or
    cutpoints (J - 1); with a fixed effect each group's free effects, plus
    the ordered model's free cutpoints."""
    if not st.fe:
        return lay.J - 1
    A = st.a[0]
    if lay.multinomial:
        fin = np.isfinite(A) & st.included[0][:, None]
        return int(np.maximum(fin.sum(axis=1) - 1, 0).sum())
    return int(st.included[0].sum()) + lay.J - 2
