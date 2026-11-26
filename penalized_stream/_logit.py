"""The penalized logit, probit and Poisson model: a path of penalties by
proximal Newton on hdfe-stream's streamed passes (`hdfe_stream.core.newton`).

The objective at a penalty lam, for coefficients b on the scale of the
(optionally standardized) covariates and group effects a (the intercept
without a fixed effect, one per level with one), is

    -(1/W) sum_i w_i loglik_i(b, a) + lam * sum_j pf_j (l1 |b_j| + (1 - l1)/2 b_j^2)

glmnet's binomial (or Poisson) objective. Each outer step is one pass over the stored
rows that gives the log-likelihood's gradient and information at the
current coefficients; the step minimizes the quadratic model plus the
penalty, which is the least-squares solver's problem (`enet_path`) on the
information with the effects profiled out exactly (hdfe-stream's
`NewtonMoments.profiled`), and the effects take their exact Newton step
given b's. A step that raises the objective is halved.

Every cross-validation model (the full sample, and each fold's training
rows) moves along the path in step with the others, so that one read of the
rows serves them all: each pass evaluates every model that has not yet
converged at the current penalty, and returns each held-out fold's
log-likelihood at its model's coefficients as well. Screening (the
sequential strong rule of Tibshirani et al. 2012) keeps each pass's
information to the covariates that can be active, with the optimality
conditions checked on the full gradient afterwards. The proximal Newton
iteration is Lee, Sun and Saunders' (2014): a quadratic model of the
log-likelihood, minimized with the penalty, and a step halved until the
objective decreases.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from hdfe_stream.core.utils import as_lazy

from ._design import parse_model
from ._folds import FOLD, with_folds
from ._solver import enet_path

# the options that go to hdfe_stream.core.newton.glm_design
LOGIT_OPTIONS = ("workdir", "storage", "dtype", "block_mb", "chunk_mb", "polars_engine",
                 "max_memory_gb", "memory_reserve", "verbose", "logger")


@dataclass
class LogitModel:
    """A compiled penalized GLM and its stored rows."""

    formula: str
    depvar: str
    names: list
    unpenalized: list
    fe: list
    fold_by: str | None
    n_folds: int
    ld: Any                      # hdfe_stream.core.newton.GLMDesign
    exprs: dict
    source: Any
    weights: Any
    weights_type: str
    seed: int = 0
    family: str = "logit"


def build(fml, data, *, unpenalized=None, weights=None, weights_type="aweights",
          n_folds=None, fold_by=None, seed=0, options=None, family="logit") -> LogitModel:
    from hdfe_stream.core.newton import glm_design

    options = dict(options or {})
    unknown = sorted(set(options) - set(LOGIT_OPTIONS) - {"n_threads"})
    if unknown:
        raise TypeError(f"unknown options: {unknown}")
    lf = as_lazy(data)
    spec, yname, names, unpen, fe, exprs = parse_model(fml, unpenalized, lf)
    if len(fe) > 1:
        raise ValueError(f"the penalized {family} absorbs at most one fixed effect (got {fe}); "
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
    ld = glm_design(joint, lf, family=family, weights=weights, weights_type=weights_type,
                    split_by=split_by, n_splits=n_folds if split_by else None, **opts)
    missing = [nm for nm in names if nm not in ld.names]
    if missing or len(ld.names) != len(names):
        ld.cleanup()
        raise ValueError(f"the compiled covariates differ: {missing or ld.names}")
    return LogitModel(formula=fml, depvar=yname, names=list(ld.names), unpenalized=unpen,
                      fe=list(fe), fold_by=fold_by if n_folds is not None else None,
                      n_folds=n_folds or 1, ld=ld, exprs=exprs, source=data, weights=weights,
                      weights_type=weights_type, seed=seed, family=family)


@dataclass
class LogitPath:
    lambdas: np.ndarray
    coef: np.ndarray              # (L, k), the covariates' own scale
    effects: np.ndarray           # (G,) at `keep` (the chosen index), or (L, G) when asked
    intercept: np.ndarray         # (L,) without a fixed effect, else zeros
    df: np.ndarray
    deviance: np.ndarray          # (L,) -2 log-likelihood of the full-sample fit
    cv_mean: np.ndarray | None
    cv_se: np.ndarray | None
    cv_folds: np.ndarray | None   # (K, L) each fold's held-out mean deviance
    criteria: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    effects_path: Any = None      # (L, G)
    scale: np.ndarray | None = None
    timings: dict = field(default_factory=dict)


def _null_effects(family, wsum, ysum):
    """Each model's effects with b = 0, from each group's summed weight and
    weighted outcome over the model's rows ((M, G) each): the link of the
    group's mean (the log odds, the probit, the log). A group whose effect
    would be infinite in the model's rows (an outcome that does not vary, or
    for Poisson is always zero) gets +-inf, and one with no rows nan: both are
    left out of the model."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "poisson":
            a = np.log(ysum) - np.log(wsum)
        elif family == "probit":
            from scipy.special import ndtri
            a = ndtri(ysum / wsum)
        else:
            a = np.log(ysum) - np.log(wsum - ysum)
    a[wsum == 0] = np.nan
    return a


def _saturated(ld):
    """Sum w loglik of the saturated model in each split and group (S, G):
    the deviance is twice the excess over the fit's log-likelihood. Zero for
    the binary families; for Poisson, sum w (y log y - y - log y!), one read
    of the rows."""
    S, G = ld.n_splits, ld.n_groups
    out = np.zeros((S, G))
    if ld.family != "poisson":
        return out
    from scipy.special import gammaln, xlogy
    for _X, y, w, f, s in ld.rows():
        t = xlogy(y, y) - y - gammaln(y + 1.0)
        np.add.at(out, (s, f), t if w is None else w * t)
    return out


def _criteria(dev, N, df, k, extra):
    """AIC, BIC, extended BIC and AICc from the deviance (-2 log-likelihood),
    `extra` the intercept or the fixed effects' parameters."""
    dft = df + extra
    xi = 1.0 - np.log(N) / (2.0 * np.log(k)) if k > 1 else 0.0
    xi = min(max(xi, 0.0), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        aicc = np.where(N - dft - 1 > 0, dev + 2 * dft * N / (N - dft - 1), np.inf)
    return {"aic": dev + 2 * dft, "bic": dev + np.log(N) * dft,
            "ebic": dev + np.log(N) * dft + 2 * xi * dft * np.log(max(k, 1)), "aicc": aicc}


class _Path:
    """The state of the models along the path (see the module docstring)."""

    def __init__(self, model: LogitModel, *, pf, l1_ratio, standardize, tol, cv, max_outer):
        ld = model.ld
        self.ld, self.pf, self.l1 = ld, np.asarray(pf, float), float(l1_ratio)
        self.tol, self.inner_tol, self.max_outer = tol, tol * 1e-3, max_outer
        k, S = len(ld.names), ld.n_splits
        self.k = k
        K = model.n_folds if cv and ld.n_splits > 1 else 0
        self.K = K
        models = [np.ones(S, bool)] + [np.arange(S) != f for f in range(K)]
        self.models = np.array(models)
        M = len(models)
        sel = self.models.astype(float)
        gw, gy = sel @ ld.group_weights, sel @ ld.group_outcomes        # (M, G)
        self.W = gw.sum(axis=1)
        if standardize:
            sel = self.models.astype(float)
            mean = sel @ ld.x_sums / self.W[:, None]
            var = sel @ ld.x_squares / self.W[:, None] - mean ** 2
            sd = np.sqrt(np.maximum(var, 0.0))
            self.sd_ok = (sd > 1e-12 * (1.0 + np.abs(mean))).all(axis=0)
            self.sd = np.where(sd > 0, sd, 1.0)
        else:
            self.sd = np.ones((M, k))
            self.sd_ok = np.ones(k, bool)
        self.b = np.zeros((M, k))
        self.a = _null_effects(ld.family, gw, gy)
        self.cur = [None] * M         # (NewtonMoments, index) at each model's point
        self.passes = 0

    # ------------------------------------------------------------ pieces
    def _pass(self, ms, B, A, cols, information=True):
        self.passes += 1
        return self.ld.newton_pass(B, A, models=self.models[ms], columns=cols,
                                   information=information)

    def _ll(self, mom, i, m):
        return float(mom.loglik[i][self.models[m]].sum())

    def _penalty(self, m, b, lam):
        if lam == 0.0:
            return 0.0
        s = b * self.sd[m]
        return lam * float(np.sum(self.pf * (self.l1 * np.abs(s)
                                             + (1.0 - self.l1) / 2.0 * s * s)))

    def objective(self, m, lam, mom=None, i=None, b=None):
        mom, i = (mom, i) if mom is not None else self.cur[m]
        b = self.b[m] if b is None else b
        return -self._ll(mom, i, m) / self.W[m] + self._penalty(m, b, lam)

    def step(self, m, lam, E):
        """The penalized Newton step of model m on the covariates E (the
        others held): (db over all covariates, da, criterion)."""
        mom, i = self.cur[m]
        cols = list(mom.columns)
        pos = np.array([cols.index(j) for j in E], dtype=np.int64)
        C, g = mom.profiled(i)
        s = self.sd[m, E]
        W = self.W[m]
        Cs = C[np.ix_(pos, pos)] / np.outer(s, s) / W     # the standardized covariates'
        gs = g[pos] / s / W
        bs = self.b[m, E] * s
        new = enet_path(np.ascontiguousarray(Cs), Cs @ bs + gs, bs, np.array([lam]),
                        self.l1, self.pf[E], np.ones(len(E), np.bool_), self.inner_tol,
                        1_000_000)[0][0]
        db = np.zeros(self.k)
        db[E] = (new - bs) / s
        dcols = np.zeros(len(cols))
        dcols[pos] = db[E]
        da = mom.effects_step(dcols, i)
        D = mom.effects_information[i] / W
        fin = np.isfinite(self.a[m])
        da = np.where(fin, da, 0.0)
        crit = max(float(np.max(np.diag(Cs) * (new - bs) ** 2, initial=0.0)),
                   float(np.max(D * da ** 2, initial=0.0)))
        return db, da, crit

    def refresh(self, ms, cols, information=True):
        """A pass at the current points of models `ms`."""
        if not ms:
            return
        mom = self._pass(ms, self.b[ms], self.a[ms], cols, information)
        for i, m in enumerate(ms):
            self.cur[m] = (mom, i)

    def solve(self, lam, E, ms):
        """Models `ms` to convergence at `lam` on the covariates E (whose
        information the passes form)."""
        cols = np.asarray(sorted(E), dtype=np.int64)
        stale = [m for m in ms if self.cur[m] is None
                 or not np.isin(cols, self.cur[m][0].columns).all()]
        self.refresh(stale, cols)
        todo = list(ms)
        outer = dict.fromkeys(ms, 0)
        while todo:
            plan = {}
            for m in todo:
                db, da, crit = self.step(m, lam, list(cols))
                plan[m] = [db, da, crit, 1.0, self.objective(m, lam)]
            pending = list(todo)
            done = []
            while pending:
                B = np.array([self.b[m] + plan[m][3] * plan[m][0] for m in pending])
                A = np.array([self.a[m] + plan[m][3] * plan[m][1] for m in pending])
                mom = self._pass(pending, B, A, cols)
                nxt = []
                for i, m in enumerate(pending):
                    obj = self.objective(m, lam, mom, i, B[i])
                    t = plan[m][3]
                    # accept a decrease (up to rounding), or a step already below
                    # the tolerance (whose change rounding can hide)
                    if (obj <= plan[m][4] + 1e-12 * (1.0 + abs(plan[m][4]))
                            or plan[m][2] * t * t < self.tol or t < 2.0 ** -10):
                        self.b[m], self.a[m] = B[i], A[i]
                        self.cur[m] = (mom, i)
                        outer[m] += 1
                        if plan[m][2] * t * t < self.tol or outer[m] >= self.max_outer:
                            done.append(m)
                    else:
                        plan[m][3] = t / 2.0
                        nxt.append(m)
                pending = nxt
            todo = [m for m in todo if m not in done]
        return {m: outer[m] for m in ms}

    def null_diagonals(self, cols):
        """A pass at every model's null fit; the full-sample model's
        profiled information's diagonal and its information's, for which
        covariates have variation left after the effects."""
        self.refresh(list(range(len(self.models))), cols)
        mom0, i0 = self.cur[0]
        C0, _ = mom0.profiled(i0)
        return np.diag(C0), np.diag(mom0.information[i0])

    def active_information(self, act):
        """The full-sample model's profiled information on the covariates
        `act` at its current point, and the information's columns."""
        mm, ii = self.cur[0]
        return mm.profiled(ii)[0], list(mm.columns)

    def violations(self, lam, E, m):
        """Covariates outside E whose gradient breaks the optimality
        conditions at zero."""
        mom, i = self.cur[m]
        g = np.abs(mom.gradient[i]) / self.sd[m] / self.W[m]
        out = np.zeros(self.k, bool)
        out[list(set(range(self.k)) - set(E))] = True
        return np.flatnonzero(out & self.usable & (g > lam * self.l1 * self.pf * (1 + 1e-6)))


class _Point:
    """What the path reads of a model's current point when the in-memory
    solver has moved it: each split's log-likelihood and the gradient, as a
    streamed pass's moments give them (one model)."""

    def __init__(self, loglik, gradient):
        self.loglik = loglik[None]
        self.gradient = gradient[None]
        self.columns = np.arange(len(gradient))


class _InMemoryPath(_Path):
    """The path's state with the rows held in memory (`_inmemory_glm`): each
    penalty's solve and the gradients by coordinate descent over the rows;
    the streamed passes only for the setup (the covariates with variation)
    and the elastic net's degrees of freedom."""

    def __init__(self, model, **kw):
        from . import _inmemory_glm as ig
        super().__init__(model, **kw)
        self.ig = ig
        self.rows = ig.GLMRows(self.ld)
        self.family = ig.FAMILIES[self.ld.family]
        self.has_fe = bool(model.fe)
        # one tolerance for the outer and inner iterations, and more (cheap)
        # iterations, as the multinomial's in-memory solver (see `_inmemory`)
        self.inner_tol = self.tol
        self.max_outer = 20 * self.max_outer
        self.outer_total = 0
        self.sweeps = 0

    def _weights(self, m):
        r = self.rows
        w = r.w * self.models[m][r.split] * np.isfinite(self.a[m])[r.f]
        return np.ascontiguousarray(w)

    def _update(self, m):
        r = self.rows
        grad, ll = self.ig._glm_scores(
            self.family, r.indptr, r.indices, r.values, r.y, self._weights(m), r.w, r.f,
            r.split, self.ld.n_splits, np.ascontiguousarray(self.b[m]),
            np.ascontiguousarray(self.a[m]))
        self.cur[m] = (_Point(ll, grad), 0)

    def refresh(self, ms, cols, information=True):
        if information:
            super().refresh(ms, cols, information=True)
        else:
            for m in ms:
                self._update(m)

    def null_diagonals(self, cols):
        """As the streamed path's, from the rows in memory (no information
        matrix): every model's gradient and log-likelihood, and the
        full-sample model's diagonals."""
        self.refresh(list(range(len(self.models))), cols, information=False)
        r = self.rows
        Hd, Cd = self.ig._null_diagonals(
            self.family, r.indptr, r.indices, r.values, r.y, self._weights(0), r.f,
            np.ascontiguousarray(self.b[0]), np.ascontiguousarray(self.a[0]),
            max(self.ld.n_groups, 1))
        return Cd, Hd

    def active_information(self, act):
        mom = self._pass([0], self.b[[0]], self.a[[0]], np.asarray(act, dtype=np.int64))
        return mom.profiled(0)[0], list(mom.columns)

    def solve(self, lam, E, ms):
        import numba as nb
        r = self.rows
        cols = np.asarray(sorted(int(c) for c in E), dtype=np.int64)
        pen = np.ascontiguousarray(self.usable & (self.pf > 0))
        pf = np.ascontiguousarray(self.pf)

        def one(m):
            b, a = self.b[m].copy(), self.a[m].copy()
            o, sw = self.ig._glm_solve(
                self.family, r.indptr, r.indices, r.values, r.y, self._weights(m), r.f,
                self.has_fe, b, a, pen, np.ascontiguousarray(self.sd[m]), pf, cols,
                float(lam), self.l1, float(self.W[m]), self.tol, self.inner_tol,
                self.max_outer)
            self.b[m], self.a[m] = b, a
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
            self.outer_total += o
            self.sweeps += sw
        return outer


def fit_path(model: LogitModel, *, l1_ratio, penalty, n_lambdas, lambda_min_ratio,
             standardize, tol, loadings=None, cv=True, max_outer=50,
             keep_effects_path=False, solver="streaming") -> LogitPath:
    """The path (or the warm-start path to a given value), with
    cross-validation over the folds when `cv`, and information criteria."""
    from ._fit import penalty_factors

    t0 = time.perf_counter()
    ld = model.ld
    names = model.names
    k, G = len(names), ld.n_groups
    pf = penalty_factors(names, model.unpenalized, loadings)
    engine = _InMemoryPath if solver == "in_memory" else _Path
    st = engine(model, pf=pf, l1_ratio=l1_ratio, standardize=standardize, tol=tol, cv=cv,
                max_outer=max_outer)
    M = len(st.models)
    allc = np.arange(k)
    # the null fits: the information of every covariate, once, for which have
    # variation left (after the fixed effect)
    Cd, Hd = st.null_diagonals(allc)
    usable = (Cd > 1e-9 * np.maximum(Hd, 1e-300)) & (Hd > 0) & st.sd_ok
    st.usable = usable
    dropped = [nm for nm, ok in zip(names, usable, strict=True) if not ok]
    st.pf = np.where(usable, st.pf, 0.0)
    unpen = [j for j in range(k) if usable[j] and pf[j] == 0.0]
    if unpen:                         # fit the unpenalized covariates first
        st.solve(0.0, unpen, list(range(M)))
    # the largest penalty: the gradient at the null fit
    mom, i = st.cur[0]
    grad = np.abs(mom.gradient[i]) / st.sd[0] / st.W[0]
    pen = usable & (st.pf > 0)
    if not pen.any():
        raise ValueError("there is no penalized covariate with variation")
    top = float(np.max(grad[pen] / st.pf[pen])) / max(l1_ratio, 1e-3)
    tops = []
    for m in range(M):
        mm, ii = st.cur[m]
        gm = np.abs(mm.gradient[ii]) / st.sd[m] / st.W[m]
        tops.append(float(np.max(gm[pen] / st.pf[pen])) / max(l1_ratio, 1e-3))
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
    L = len(lambdas)
    coef = np.zeros((L, k))
    eff = np.zeros((L, G)) if keep_effects_path or G == 1 else None
    ll = np.zeros((L, M, ld.n_splits))
    held_w = np.zeros((L, M))
    sat = _saturated(ld)                    # (S, G); zero for the binary families
    held_sat = np.zeros((L, M))
    df = np.zeros(L)
    ever = np.zeros(k, bool)
    prev = top
    steps = []
    for li, lam in enumerate(lambdas):
        # the strong rule, over every model
        strong = np.zeros(k, bool)
        for m in range(M):
            mm, ii = st.cur[m]
            g = np.abs(mm.gradient[ii]) / st.sd[m] / st.W[m]
            strong |= g >= st.l1 * st.pf * (2 * lam - prev)
        E = set(np.flatnonzero(usable & (strong | ever | (st.pf == 0) |
                                          (st.b != 0).any(axis=0))))
        if not E:
            E = {int(np.argmax(np.where(pen, grad, -1)))}
        # at or above a model's own largest penalty its fit is the null fit
        ms = [m for m in range(M) if lam < tops[m] * (1 - 1e-12)]
        n_out = 0
        while ms:
            outer = st.solve(lam, E, ms)
            n_out += sum(outer.values())
            bad = {m: st.violations(lam, E, m) for m in ms}
            add = set().union(*[set(v.tolist()) for v in bad.values()])
            if not add:
                break
            E |= add
            ms = [m for m in ms if len(bad[m])]
        steps.append(n_out)
        prev = lam
        ever |= (st.b != 0).any(axis=0)
        coef[li] = st.b[0]
        if eff is not None:
            eff[li] = st.a[0]
        for m in range(M):
            mm, ii = st.cur[m]
            ll[li, m] = mm.loglik[ii]
        if model.n_folds > 1 and st.K:
            fin = np.isfinite(st.a)                                   # (M, G)
            for f in range(st.K):
                held_w[li, f + 1] = float((ld.group_weights[f] * fin[f + 1]).sum())
                held_sat[li, f + 1] = float((sat[f] * fin[f + 1]).sum())
        # degrees of freedom: the active set (with the ridge part's shrinkage)
        act = np.flatnonzero(st.b[0] != 0)
        if l1_ratio >= 1.0 or not len(act):
            df[li] = len(act)
        else:
            Cp, cl = st.active_information(act)
            pos = [cl.index(j) for j in act]
            s = st.sd[0, act]
            Ca = Cp[np.ix_(pos, pos)] / np.outer(s, s) / st.W[0]
            df[li] = float(np.trace(np.linalg.solve(
                Ca + lam * (1 - l1_ratio) * np.diag(st.pf[act]), Ca)))
    effects = st.a[0].copy()
    m2ll = -2.0 * ll[:, 0].sum(axis=1)
    # the deviance against the saturated model (for the binary families,
    # -2 loglik); the criteria from -2 loglik
    dev = m2ll + 2.0 * sat.sum()
    N = ld.n_obs if model.weights_type != "fweights" else ld.weight_sum
    extra = G
    crit = _criteria(m2ll, N, df, k, extra)
    cv_mean = cv_se = cv_folds = None
    if st.K:
        K = st.K
        dev_f = np.array([-2.0 * (ll[:, f + 1, f] - held_sat[:, f + 1])
                          for f in range(K)])                              # (K, L)
        W_f = held_w[:, 1:].T                                             # (K, L)
        cv_folds = dev_f / W_f
        cv_mean = dev_f.sum(axis=0) / W_f.sum(axis=0)
        share = W_f / W_f.sum(axis=0)
        cv_se = np.sqrt((share * (cv_folds - cv_mean) ** 2).sum(axis=0) / (K - 1))
    intercept = (np.zeros(L) if model.fe else
                 (eff[:, 0] if eff is not None else np.full(L, np.nan)))
    return LogitPath(lambdas=lambdas, coef=coef, effects=effects, intercept=intercept, df=df,
                     deviance=dev, cv_mean=cv_mean, cv_se=cv_se, cv_folds=cv_folds,
                     criteria=crit, dropped=dropped, effects_path=eff, scale=st.sd[0],
                     timings={"solve_seconds": round(time.perf_counter() - t0, 4),
                              "passes": st.passes, "outer_steps": steps,
                              "models": M, "solver": solver,
                              **({"inner_sweeps": st.sweeps} if solver == "in_memory"
                                 else {})})
