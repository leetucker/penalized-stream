"""The in-memory solver for the penalized multinomial logit (``solver="in_memory"``):
the rows held in memory as a sparse design, and each penalty's fit by
coordinate descent over them (Friedman, Hastie and Tibshirani 2010), in
place of the streamed passes' information matrices.

Each outer iteration takes the Newton quadratic of the log-likelihood in the
linear predictors -- per row the gradient r_i = w_i (y_i - p_i) and the
curvature W_i = w_i (diag p_i - p_i p_i'), for the J levels -- and minimizes
it, plus the penalty, by block coordinate descent: a block is one design
column's coefficients for every level (or, with a fixed effect, one group's
effects). With an intercept the columns are centered implicitly, which keeps
the design sparse. Each block's J x J curvature, sum_i x_ic^2 W_i, is formed
in one pass over its rows and reused for up to MAX_STALE outer iterations;
the working residual, r_i - W_i deta_i, is kept up to date as blocks move,
so an update costs the column's nonzeros times J. The block's own problem is
small and solved exactly: a lasso with the shift common to the levels
(ungrouped), the group norm (grouped), or a linear system (an unpenalized
block). A step that raises the objective is halved.

The outer and inner iterations share one tolerance: an inexact proximal
Newton method (Lee, Sun and Saunders 2014; Yuan, Ho and Lin 2012), each
quadratic solved only as accurately as the outer iteration's progress
warrants. On correlated columns (a factor's indicators) coordinate descent
converges linearly and slowly; every ANDERSON + 1 iterations the iterates
are extrapolated (Anderson acceleration, Anderson 1965, regularized as in
Scieur, d'Aspremont and Bach 2016 and safeguarded as in Bertrand and Massias
2021, who extrapolate coordinate descent's sweeps; here it is the outer
iterates), and the extrapolated point is kept only when it lowers the
objective.

Sources. Coordinate descent with a working residual (each update costs the
column's nonzeros), warm starts down the path, and the active-set strategy
are Friedman, Hastie and Tibshirani's (2010), as is the multinomial logit's
symmetric form, with each covariate's shift across the levels set by the
penalty. The grouped penalty's block update is
Simon, Friedman and Hastie's (2013). The screening is Tibshirani et al.'s
(2012) sequential strong rule. Reusing the curvature for a few iterations is
a lazy Hessian (Doikov, Chayti and Jaggi 2023). The implicit centering of
the columns is a reparametrization of the intercept (as Frisch-Waugh-Lovell
partialling), done with sums so that the design stays sparse.

The objective, the standardization, the penalty path, the screening and the
cross-validation are the streamed solver's (`_categorical`): this module
replaces only the per-penalty solve and the gradients, so the two solvers'
fits agree to the tolerance.
"""

from __future__ import annotations

import numba as nb
import numpy as np

# the largest change in a group effect a step starts from (as the streamed solver's)
MAX_EFFECT_STEP = 5.0
MAX_STALE = 3
ANDERSON = 5


# --------------------------------------------------------------------------
# small exact block problems
# --------------------------------------------------------------------------

@nb.njit(cache=True)
def _best_shift(x, a, r):
    """t minimizing sum_j a |x_j + t| + r/2 (x_j + t)^2 (the derivative is
    increasing in t); with r = 0 and an even number of x, the point of the
    median interval nearest 0."""
    m = x.shape[0]
    z = np.sort(-x)
    S = 0.0
    for j in range(m):
        S += x[j]
    lo = -1e300
    for i in range(m + 1):
        hi = z[i] if i < m else 1e300
        if r > 0.0:
            t = -(a * (2 * i - m) / r + S) / m
            if lo <= t <= hi:
                return t
        elif 2 * i == m:
            if lo <= 0.0 <= hi:
                return 0.0
            return lo if abs(lo) < abs(hi) else hi
        if i < m:
            below = a * (2 * i - m) + r * (S + m * z[i])
            above = a * (2 * (i + 1) - m) + r * (S + m * z[i])
            if below <= 0.0 <= above:
                return z[i]
        lo = hi
    return 0.0


@nb.njit(cache=True)
def _lasso_block(H, c, x0, free, sym, a, rho, tol):
    """min_x 1/2 x'Hx - c'x + sum_free (a |x| + rho/2 x^2), x fixed (x0) off
    `free`: coordinate descent, with, for a symmetric block (`sym`, H a
    shift common to the slots does not change), the shift that minimizes
    the penalty after each sweep."""
    m = x0.shape[0]
    x = x0.copy()
    for _ in range(500):
        dm = 0.0
        for i in range(m):
            if not free[i]:
                continue
            hii = H[i, i]
            if hii + rho <= 0.0:
                continue
            z = c[i]
            for j in range(m):
                if j != i:
                    z -= H[i, j] * x[j]
            if z > a:
                v = (z - a) / (hii + rho)
            elif z < -a:
                v = (z + a) / (hii + rho)
            else:
                v = 0.0
            d = v - x[i]
            if hii * d * d > dm:
                dm = hii * d * d
            x[i] = v
        if sym and (a > 0.0 or rho > 0.0):
            t = _best_shift(x, a, rho)
            if t != 0.0:
                for i in range(m):
                    x[i] += t
        if dm < tol:
            break
    return x


@nb.njit(cache=True)
def _group_block(H, c, a, rho):
    """min_x 1/2 x'Hx - c'x + a ||x|| + rho/2 ||x||^2 (H symmetric PSD):
    zero if ||c|| <= a, else from H's eigendecomposition and the norm t of
    the solution, ||(H + (rho + a/t) I)^-1 c|| = t (bisection)."""
    m = c.shape[0]
    cn = np.sqrt(np.sum(c * c))
    if cn <= a:
        return np.zeros(m)
    d, q = np.linalg.eigh(H)
    ct = q.T @ c
    big = 1e-12 * (1.0 + abs(d[m - 1]))
    dmin = 1e300
    for i in range(m):
        if d[i] + rho > big and d[i] + rho < dmin:
            dmin = d[i] + rho
    lo, hi = 0.0, cn / dmin + 1e-300
    for _ in range(200):
        t = 0.5 * (lo + hi)
        s = 0.0
        for i in range(m):
            if d[i] + rho > big:
                s += (ct[i] / (d[i] + rho + a / t)) ** 2
        if np.sqrt(s) > t:
            lo = t
        else:
            hi = t
        if hi - lo <= 1e-15 * hi:
            break
    t = 0.5 * (lo + hi)
    out = np.zeros(m)
    for i in range(m):
        if d[i] + rho > big:
            out += q[:, i] * (ct[i] / (d[i] + rho + a / t))
    return out


@nb.njit(cache=True)
def _solve_free(H, c, free):
    """The minimizer of 1/2 d'Hd - c'd over the `free` slots (the others 0),
    by the pseudo-inverse (a group's effects are identified only up to a
    shift common to its levels)."""
    m = c.shape[0]
    idx = np.flatnonzero(free)
    out = np.zeros(m)
    if not len(idx):
        return out
    Hf = np.empty((len(idx), len(idx)))
    cf = np.empty(len(idx))
    for i in range(len(idx)):
        cf[i] = c[idx[i]]
        for j in range(len(idx)):
            Hf[i, j] = H[idx[i], idx[j]]
    d, q = np.linalg.eigh(Hf)
    ct = q.T @ cf
    big = 1e-10 * (1.0 + abs(d[len(idx) - 1]))
    sol = np.zeros(len(idx))
    for i in range(len(idx)):
        if d[i] > big:
            sol += q[:, i] * (ct[i] / d[i])
    for i in range(len(idx)):
        out[idx[i]] = sol[i]
    return out


# --------------------------------------------------------------------------
# the multinomial logit: one model at one penalty
# --------------------------------------------------------------------------

@nb.njit(cache=True)
def _softmax_rows(eta, p):
    n, J = eta.shape
    for i in range(n):
        top = -np.inf
        for lv in range(J):
            if eta[i, lv] > top:
                top = eta[i, lv]
        if not top > -np.inf:
            # a row of a group the model leaves out (nan effects): no
            # probabilities (its weight in the model is zero)
            for lv in range(J):
                p[i, lv] = np.nan
            continue
        s = 0.0
        for lv in range(J):
            v = np.exp(eta[i, lv] - top) if eta[i, lv] > -np.inf else 0.0
            p[i, lv] = v
            s += v
        for lv in range(J):
            p[i, lv] /= s


@nb.njit(cache=True)
def _loglik(p, y, w):
    """Sum w log p_y over the rows with weight (-inf if one has p_y = 0)."""
    ll = 0.0
    for i in range(y.shape[0]):
        if w[i] > 0.0:
            v = p[i, y[i]]
            if v <= 0.0:
                return -np.inf
            ll += w[i] * np.log(v)
    return ll


@nb.njit(cache=True)
def _penalty(B, pen, s, pf, lam, l1, grouped):
    k, J = B.shape
    out = 0.0
    for c in range(k):
        if not pen[c]:
            continue
        sq, ab = 0.0, 0.0
        for lv in range(J):
            z = B[c, lv] * s[c]
            sq += z * z
            ab += abs(z)
        if grouped:
            out += pf[c] * (l1 * np.sqrt(sq) + (1.0 - l1) / 2.0 * sq)
        else:
            out += pf[c] * (l1 * ab + (1.0 - l1) / 2.0 * sq)
    return lam * out


@nb.njit(cache=True)
def _eta(indptr, indices, values, B, A, f, has_fe, n):
    k, J = B.shape
    eta = np.zeros((n, J))
    if has_fe:
        for i in range(n):
            for lv in range(J):
                eta[i, lv] = A[f[i], lv]
    for c in range(k):
        for t in range(indptr[c], indptr[c + 1]):
            i = indices[t]
            v = values[t]
            for lv in range(J):
                if B[c, lv] != 0.0:
                    eta[i, lv] += v * B[c, lv]
    return eta


@nb.njit(cache=True)
def _residual_update(r, pr, w, rows, vals, unit, lo, hi, u, J):
    """r_i -= x_i W_i u over the rows rows[lo:hi] (x_i = vals[t], or 1 when
    `unit`), W_i = w_i (diag pr_i - pr_i pr_i')."""
    for t in range(lo, hi):
        i = rows[t]
        wi = w[i]
        if wi <= 0.0:
            continue
        x = 1.0 if unit else vals[t]
        pu = 0.0
        for lv in range(J):
            pu += pr[i, lv] * u[lv]
        for lv in range(J):
            r[i, lv] -= x * wi * pr[i, lv] * (u[lv] - pu)


@nb.njit(cache=True)
def _finite_diff(A, A0):
    """A - A0 where both are finite, else 0 (levels a group never has)."""
    out = np.zeros_like(A)
    for g in range(A.shape[0]):
        for lv in range(A.shape[1]):
            if np.isfinite(A[g, lv]) and np.isfinite(A0[g, lv]):
                out[g, lv] = A[g, lv] - A0[g, lv]
    return out


@nb.njit(cache=True)
def _column_groups(indptr, indices, f, w, cols, k, G):
    """For each column of `cols`, the groups its rows (those with weight)
    fall in: (ptr (k + 1), groups), a column's groups[ptr[c]:ptr[c + 1]]."""
    mark = np.full(G, -1, np.int64)
    cnt = np.zeros(k + 1, np.int64)
    for ci in range(cols.shape[0]):
        c = cols[ci]
        for t in range(indptr[c], indptr[c + 1]):
            i = indices[t]
            g = f[i]
            if w[i] > 0.0 and mark[g] != c:
                mark[g] = c
                cnt[c + 1] += 1
    ptr = np.cumsum(cnt)
    out = np.empty(ptr[k], np.int64)
    mark[:] = -1
    fill = ptr[:k].copy()
    for ci in range(cols.shape[0]):
        c = cols[ci]
        for t in range(indptr[c], indptr[c + 1]):
            i = indices[t]
            g = f[i]
            if w[i] > 0.0 and mark[g] != c:
                mark[g] = c
                out[fill[c]] = g
                fill[c] += 1
    return ptr, out


@nb.njit(cache=True, nogil=True)
def _mnl_solve(indptr, indices, values, y, w, f, gptr, grows, has_fe, B, A, free, pen, sym,
               s, pf, cols, lam, l1, grouped, Wm, tol, inner_tol, max_outer, ic):
    """Model state B (k x J coefficients) and A (G x J effects) to the
    minimum at `lam` over the blocks `cols` (others held): returns the
    outer iterations and the inner sweeps.

    With a fixed effect each column is centered within the groups, on its
    group means weighted by the curvature: M_gc = H_g^+ S_gc, with H_g the
    group's curvature sum_g W_i and S_gc = sum_g x_ic W_i (J x J each). So
    centered, a column is orthogonal to the groups' indicators in the
    curvature, each group's effects take their exact step (H_g^+ times the
    group's total residual) once per outer iteration, and the columns'
    coordinate descent does not contend with the effects: a column's block
    gradient gains -sum_g M_gc' (R_g - T_g), with R_g the group's total
    residual at the iteration's start and T_g = sum_c S_gc db_c, and its
    curvature sum x^2 W - sum_g S_gc H_g^+ S_gc; each update moves T_g and the
    effects' change o_g -= M_gc db.

    With an intercept (column `ic`, no fixed effect) the covariates are
    centered: each column's block is solved in x - mean(x),
    which the intercept would otherwise be bound up with (0/1 indicators and
    a column of ones slow coordinate descent to a crawl), without making
    the design dense -- the centering's part of each block's gradient and
    curvature comes from per-column sums (sum x W, the totals sum r and sum
    W) and from the change common to every row's linear predictors (`o`),
    which is the intercept's change."""
    n = y.shape[0]
    k, J = B.shape
    G = A.shape[0]
    center = ic >= 0 and not has_fe
    # the columns' weighted means (the centering)
    mean = np.zeros(k)
    if center:
        wsum = 0.0
        for i in range(n):
            wsum += w[i]
        for c in range(k):
            acc = 0.0
            for t in range(indptr[c], indptr[c + 1]):
                acc += w[indices[t]] * values[t]
            mean[c] = acc / wsum if wsum > 0 else 0.0
        mean[ic] = 0.0
    R = np.zeros(J)
    o = np.zeros(J)
    T = np.zeros(J)
    eta = _eta(indptr, indices, values, B, A, f, has_fe, n)
    p = np.empty((n, J))
    _softmax_rows(eta, p)
    ll = _loglik(p, y, w)
    obj = -ll / Wm + _penalty(B, pen, s, pf, lam, l1, grouped)
    outer = 0
    sweeps = 0
    r = np.empty((n, J))
    Hc = np.zeros((J, J))
    gc = np.zeros(J)
    db = np.zeros(J)
    e = np.zeros(J)
    x0 = np.zeros(J)
    cs = np.zeros(J)
    rhs = np.zeros(J)
    Wt = np.zeros((J, J))
    Sx = np.zeros((k, J, J))
    Q = np.zeros((k, J, J))
    PA = np.zeros((G, J, J))
    Pi = np.zeros((J, J))
    gfree = np.zeros(G, np.bool_)
    pc = np.empty((n, J))          # the probabilities the curvature is at
    hdB = np.zeros((k, J))         # each coefficient's curvature (standardized, per weight)
    hdA = np.zeros((G, J))         # each effect's
    valid = np.zeros(k, np.bool_)  # the columns whose block is at pc
    stale = 0
    last_step = 1.0
    HB = np.zeros((ANDERSON + 1, k, J))
    HA = np.zeros((ANDERSON + 1, G, J))
    nh = 0
    # with a fixed effect: each column's groups, and per (column, group) its
    # sum x W and its centering matrix; each group's total residual, T_g and
    # the effects' change
    if has_fe:
        cgp, cgg = _column_groups(indptr, indices, f, w, cols, k, G)
    else:
        cgp, cgg = np.zeros(k + 1, np.int64), np.zeros(0, np.int64)
    cgS = np.zeros((cgg.shape[0], J, J))
    cgM = np.zeros((cgg.shape[0], J, J))
    pos = np.zeros(G, np.int64)
    Sg = np.zeros((J, J))
    Rg = np.zeros((G, J))
    Tg = np.zeros((G, J))
    og = np.zeros((G, J))
    # an inexact Newton iteration: each outer iteration's quadratic is solved
    # only as accurately as the iteration's progress warrants (1% of the last
    # step's size, never looser than the outer tolerance), and the iteration
    # stops only after a step solved to `inner_tol`
    itol = tol
    for _ in range(max_outer):
        outer += 1
        tight = itol <= inner_tol
        o[:] = 0.0
        T[:] = 0.0
        B0 = B.copy()
        A0 = A.copy()
        crit = 0.0
        # the gradient's part at p: the residual r_i = w_i (y_i - p_i) (kept
        # up to date as the blocks move, r_i - W_i deta_i, so that a block's
        # gradient costs its rows times J) and its total
        R[:] = 0.0
        for i in range(n):
            wi = w[i]
            for lv in range(J):
                v = wi * ((1.0 if y[i] == lv else 0.0) - p[i, lv]) if wi > 0.0 else 0.0
                r[i, lv] = v
                R[lv] += v
        # the curvature: formed at the start, then reused for up to MAX_STALE
        # iterations (the line search keeps each step a descent), unless the
        # last step had to be shortened
        refresh = outer == 1 or stale >= MAX_STALE or last_step < 1.0
        stale = 0 if refresh else stale + 1
        if refresh:
            pc[:, :] = p
            valid[:] = False
            if center:
                Wt[:, :] = 0.0
                for i in range(n):
                    wi = w[i]
                    if wi <= 0.0:
                        continue
                    for lv in range(J):
                        pl = p[i, lv]
                        Wt[lv, lv] += wi * pl
                        for m in range(J):
                            Wt[lv, m] -= wi * pl * p[i, m]
            if has_fe:
                for g in range(G):
                    lo, hi = gptr[g], gptr[g + 1]
                    gfree[g] = False
                    if hi == lo:
                        continue
                    fr = np.zeros(J, np.bool_)
                    for lv in range(J):
                        fr[lv] = A[g, lv] > -np.inf and not np.isnan(A[g, lv])
                    if not fr.any():
                        continue
                    gfree[g] = True
                    Hc[:, :] = 0.0
                    for t in range(lo, hi):
                        i = grows[t]
                        wi = w[i]
                        if wi <= 0.0:
                            continue
                        for lv in range(J):
                            pl = p[i, lv]
                            Hc[lv, lv] += wi * pl
                            for m in range(J):
                                Hc[lv, m] -= wi * pl * p[i, m]
                    for lv in range(J):
                        hdA[g, lv] = Hc[lv, lv] / Wm
                    # the pseudo-inverse on the free levels, one column at a time
                    for m in range(J):
                        e[:] = 0.0
                        e[m] = 1.0
                        PA[g, :, m] = _solve_free(Hc, e, fr)
            if center:
                fr_all = np.ones(J, np.bool_)
                for m in range(J):
                    e[:] = 0.0
                    e[m] = 1.0
                    Pi[:, m] = _solve_free(Wt / Wm, e, fr_all)
        # each active column's block (and, centered, its sum x W) at pc, in one
        # pass over its rows, on the upper triangle
        for ci in range(cols.shape[0]):
            c = cols[ci]
            if (center and c == ic) or valid[c]:
                continue
            valid[c] = True
            Hc[:, :] = 0.0
            S_c = Sx[c]
            S_c[:, :] = 0.0
            if has_fe:
                for idx in range(cgp[c], cgp[c + 1]):
                    pos[cgg[idx]] = idx
                    cgS[idx, :, :] = 0.0
            for t in range(indptr[c], indptr[c + 1]):
                i = indices[t]
                wi = w[i]
                if wi <= 0.0:
                    continue
                xs = values[t] * wi
                xx = values[t] * xs
                if has_fe:
                    Sg = cgS[pos[f[i]]]
                for lv in range(J):
                    pl = pc[i, lv]
                    for m in range(lv, J):
                        wlm = pl * ((1.0 if lv == m else 0.0) - pc[i, m])
                        Hc[lv, m] += xx * wlm
                        if center:
                            S_c[lv, m] += xs * wlm
                        if has_fe:
                            Sg[lv, m] += xs * wlm
            for lv in range(J):
                for m in range(lv + 1, J):
                    Hc[m, lv] = Hc[lv, m]
                    S_c[m, lv] = S_c[lv, m]
            if has_fe:
                # centered within the groups: M_gc = H_g^+ S_gc, and the
                # curvature less sum_g S_gc M_gc
                for idx in range(cgp[c], cgp[c + 1]):
                    g = cgg[idx]
                    Sg = cgS[idx]
                    for lv in range(J):
                        for m in range(lv + 1, J):
                            Sg[m, lv] = Sg[lv, m]
                    if not gfree[g]:
                        cgM[idx, :, :] = 0.0
                        continue
                    Mg = PA[g] @ Sg
                    cgM[idx] = Mg
                    Hc -= Sg @ Mg
            if center:
                mc = mean[c]
                for lv in range(J):
                    for m in range(J):
                        Hc[lv, m] += -2.0 * mc * S_c[lv, m] + mc * mc * Wt[lv, m]
            sc = s[c]
            for lv in range(J):
                for m in range(J):
                    Q[c, lv, m] = Hc[lv, m] / (sc * sc * Wm)
        if has_fe:
            # the groups' effects: their exact step, which the centered
            # columns do not change
            Rg[:, :] = 0.0
            Tg[:, :] = 0.0
            for i in range(n):
                if w[i] > 0.0:
                    for lv in range(J):
                        Rg[f[i], lv] += r[i, lv]
            for g in range(G):
                if gfree[g]:
                    og[g] = PA[g] @ Rg[g]
                else:
                    og[g, :] = 0.0
        # the inner problem: block coordinate descent on the quadratic at p
        for _sweep in range(100_000):
            sweeps += 1
            dmax = 0.0
            for ci in range(cols.shape[0]):
                c = cols[ci]
                if center and c == ic:
                    # the intercept: the change common to every row
                    gi_ = (R - T - Wt @ o) / Wm
                    dd = Pi @ gi_
                    for lv in range(J):
                        hdB[c, lv] = Wt[lv, lv] / Wm
                        if dd[lv] != 0.0:
                            v = Wt[lv, lv] / Wm * dd[lv] * dd[lv]
                            if v > dmax:
                                dmax = v
                    o += dd
                    continue
                gc[:] = 0.0
                for t in range(indptr[c], indptr[c + 1]):
                    i = indices[t]
                    x = values[t]
                    for lv in range(J):
                        gc[lv] += x * r[i, lv]
                sc = s[c]
                if has_fe:
                    for idx in range(cgp[c], cgp[c + 1]):
                        g = cgg[idx]
                        for lv in range(J):
                            acc = 0.0
                            for m in range(J):
                                acc += cgM[idx, m, lv] * (Rg[g, m] - Tg[g, m])
                            gc[lv] -= acc
                if center:
                    mc = mean[c]
                    for lv in range(J):
                        acc = mc * (R[lv] - T[lv])
                        for m in range(J):
                            acc += (Sx[c, lv, m] - mc * Wt[lv, m]) * o[m]
                        gc[lv] -= acc
                # the block on the standardized scale, per unit of weight
                Hs = Q[c]
                for lv in range(J):
                    x0[lv] = B[c, lv] * sc
                    cs[lv] = gc[lv] / (sc * Wm)
                for lv in range(J):
                    acc = cs[lv]
                    for m in range(J):
                        acc += Hs[lv, m] * x0[m]
                    rhs[lv] = acc
                fr = free[c]
                if pen[c]:
                    a = lam * l1 * pf[c]
                    rho = lam * (1.0 - l1) * pf[c]
                    if grouped:
                        xn = _group_block(Hs, rhs, a, rho)
                    else:
                        xn = _lasso_block(Hs, rhs, x0, fr, sym[c], a, rho, itol)
                else:
                    xn = x0 + _solve_free(Hs, cs, fr)
                any_change = False
                for lv in range(J):
                    hdB[c, lv] = Hs[lv, lv]
                    if not fr[lv]:
                        xn[lv] = x0[lv]
                    dz = xn[lv] - x0[lv]
                    db[lv] = dz / sc
                    if dz != 0.0:
                        any_change = True
                        v = Hs[lv, lv] * dz * dz
                        if v > dmax:
                            dmax = v
                if any_change:
                    _residual_update(r, pc, w, indices, values, False, indptr[c], indptr[c + 1], db, J)
                    if has_fe:
                        for idx in range(cgp[c], cgp[c + 1]):
                            g = cgg[idx]
                            Tg[g] += cgS[idx] @ db
                            og[g] -= cgM[idx] @ db
                    if center:
                        for lv in range(J):
                            acc = 0.0
                            for m in range(J):
                                acc += Sx[c, lv, m] * db[m]
                            T[lv] += acc
                            o[lv] -= mean[c] * db[lv]
                    for lv in range(J):
                        B[c, lv] = xn[lv] / sc
            if dmax < itol:
                break
        if center:
            # the intercept's change: the common change, less the centering's
            for lv in range(J):
                B[ic, lv] = B0[ic, lv] + o[lv]
        if has_fe:
            for g in range(G):
                if gfree[g]:
                    for lv in range(J):
                        if np.isfinite(A0[g, lv]):
                            A[g, lv] = A0[g, lv] + og[g, lv]
        deta = _eta(indptr, indices, values, B - B0, _finite_diff(A, A0), f, has_fe, n)
        # the step's size, weighted by the curvature (the streamed solver's test)
        dB = B - B0
        dA = A - A0
        for c in range(k):
            for lv in range(J):
                if dB[c, lv] != 0.0:
                    crit = max(crit, hdB[c, lv] * (dB[c, lv] * s[c]) ** 2)
        if has_fe:
            for g in range(G):
                for lv in range(J):
                    if np.isfinite(dA[g, lv]) and dA[g, lv] != 0.0:
                        crit = max(crit, hdA[g, lv] * dA[g, lv] ** 2)
        # a trust region for the group effects, then halve a step that raises
        # the objective
        t0 = 1.0
        if has_fe:
            big = 0.0
            for g in range(G):
                for lv in range(J):
                    if np.isfinite(dA[g, lv]) and abs(dA[g, lv]) > big:
                        big = abs(dA[g, lv])
            if big > 5.0:
                t0 = 5.0 / big
        step = t0
        accepted = False
        pn = np.empty((n, J))
        for _h in range(40):
            Bt = B0 + step * dB
            At = A0.copy()
            if has_fe:
                for g in range(G):
                    for lv in range(J):
                        if np.isfinite(dA[g, lv]):
                            At[g, lv] = A0[g, lv] + step * dA[g, lv]
            et = eta + step * deta
            _softmax_rows(et, pn)
            lln = _loglik(pn, y, w)
            on = -lln / Wm + _penalty(Bt, pen, s, pf, lam, l1, grouped)
            if np.isfinite(on) and (on <= obj + 1e-12 * (1.0 + abs(obj))
                                    or (crit * step * step < tol and t0 == 1.0)):
                B[:, :] = Bt
                A[:, :] = At
                eta = et
                p[:, :] = pn
                obj = on
                accepted = True
                if center:
                    # the intercept's level 0 back to 0 (a shift common to the
                    # levels leaves the probabilities as they are)
                    sh = B[ic, 0]
                    if sh != 0.0:
                        for lv in range(J):
                            B[ic, lv] -= sh
                        for i in range(n):
                            for lv in range(J):
                                eta[i, lv] -= sh
                break
            step /= 2.0
        if not accepted:
            B[:, :] = B0
            A[:, :] = A0
            break
        last_step = step
        # converged: the full step (no trust region, not halved), solved
        # tightly, is below the tolerance
        if crit < tol and t0 == 1.0 and tight:
            break
        itol = max(inner_tol, min(tol, 0.01 * crit))
        # Anderson extrapolation of the iterates (Bertrand and Massias 2021):
        # coordinate descent on correlated columns (a factor's indicators)
        # converges linearly and slowly, along a few directions, which the
        # last ANDERSON + 1 iterates reveal; the extrapolated point is kept
        # only if it lowers the objective
        HB[nh] = B
        HA[nh] = A
        nh += 1
        if nh == ANDERSON + 1:
            nh = 0
            M = np.zeros((ANDERSON, ANDERSON))
            for a_ in range(ANDERSON):
                for b_ in range(a_, ANDERSON):
                    acc = 0.0
                    for c in range(k):
                        for lv in range(J):
                            acc += ((HB[a_ + 1, c, lv] - HB[a_, c, lv])
                                    * (HB[b_ + 1, c, lv] - HB[b_, c, lv]))
                    if has_fe:
                        for g in range(G):
                            for lv in range(J):
                                if np.isfinite(A[g, lv]):
                                    acc += ((HA[a_ + 1, g, lv] - HA[a_, g, lv])
                                            * (HA[b_ + 1, g, lv] - HA[b_, g, lv]))
                    M[a_, b_] = acc
                    M[b_, a_] = acc
            tr = 0.0
            for a_ in range(ANDERSON):
                tr += M[a_, a_]
            if tr > 0.0:
                for a_ in range(ANDERSON):
                    M[a_, a_] += 1e-10 * tr
                z = np.linalg.solve(M, np.ones(ANDERSON))
                zs = np.sum(z)
                if zs != 0.0 and np.all(np.isfinite(z)):
                    cw = z / zs
                    Be = np.zeros((k, J))
                    Ae = A.copy()
                    for a_ in range(ANDERSON):
                        Be += cw[a_] * HB[a_ + 1]
                    if has_fe:
                        for g in range(G):
                            for lv in range(J):
                                if np.isfinite(A[g, lv]):
                                    acc = 0.0
                                    for a_ in range(ANDERSON):
                                        acc += cw[a_] * HA[a_ + 1, g, lv]
                                    Ae[g, lv] = acc
                    ee = _eta(indptr, indices, values, Be, Ae, f, has_fe, n)
                    _softmax_rows(ee, pn)
                    one = -_loglik(pn, y, w) / Wm + _penalty(Be, pen, s, pf, lam, l1, grouped)
                    if np.isfinite(one) and one < obj:
                        B[:, :] = Be
                        A[:, :] = Ae
                        eta = ee
                        p[:, :] = pn
                        obj = one
    return outer, sweeps


@nb.njit(cache=True, nogil=True)
def _mnl_scores(indptr, indices, values, y, w, f, has_fe, B, A, S, split):
    """The log-likelihood's gradient in B (k x J) and the log-likelihood of
    each split (S,), at B, A."""
    n = y.shape[0]
    k, J = B.shape
    eta = _eta(indptr, indices, values, B, A, f, has_fe, n)
    p = np.empty((n, J))
    _softmax_rows(eta, p)
    grad = np.zeros((k, J))
    for c in range(k):
        for t in range(indptr[c], indptr[c + 1]):
            i = indices[t]
            wi = w[i]
            if wi <= 0.0:
                continue
            for lv in range(J):
                yl = 1.0 if y[i] == lv else 0.0
                grad[c, lv] += values[t] * wi * (yl - p[i, lv])
    return grad, p


@nb.njit(cache=True, nogil=True)
def _split_loglik(p, y, w_all, split, S, include):
    """Each split's sum w log p_y over the rows `include` takes (the model's
    groups), with the rows' own weights (not the model's training mask)."""
    out = np.zeros(S)
    for i in range(y.shape[0]):
        if include[i] and w_all[i] > 0.0:
            v = p[i, y[i]]
            out[split[i]] += w_all[i] * (np.log(v) if v > 0.0 else -np.inf)
    return out


# --------------------------------------------------------------------------
# the rows in memory
# --------------------------------------------------------------------------

class Rows:
    """The stored rows of a `LogitDesign` as a sparse design (CSC: indptr,
    indices, values), with the outcome, weights, groups and splits."""

    def __init__(self, ld):
        import scipy.sparse as sp
        parts, ys, ws, fs, ss = [], [], [], [], []
        for X, y, w, f, s in ld.rows():
            parts.append(sp.csr_matrix(np.asarray(X, np.float64)))
            ys.append(np.asarray(y, np.int64))
            ws.append(np.ones(len(y)) if w is None else np.asarray(w, np.float64))
            fs.append(np.asarray(f, np.int64))
            ss.append(np.asarray(s, np.int64))
        Xc = sp.vstack(parts).tocsc()
        Xc.sort_indices()
        self.indptr = Xc.indptr.astype(np.int64)
        self.indices = Xc.indices.astype(np.int64)
        self.values = Xc.data.astype(np.float64)
        self.y = np.concatenate(ys)
        self.w = np.concatenate(ws)
        self.f = np.concatenate(fs)
        self.split = np.concatenate(ss)
        self.n = len(self.y)
        G = max(ld.n_groups, 1)
        order = np.argsort(self.f, kind="stable")
        self.grows = order.astype(np.int64)
        self.gptr = np.searchsorted(self.f[order], np.arange(G + 1)).astype(np.int64)


# the last-level cache assumed where the machine does not report one
DEFAULT_CACHE_BYTES = 32 * 2 ** 20
# the most per-row state the in-memory solver is chosen for, whatever cache the
# machine reports: a server's large last-level cache is shared with the rest of
# its socket, and its many threads speed the streamed solver, so there the
# solvers cross over at a few megabytes of state (about 3 MB on a 16-vCPU Xeon
# with 480 MB of L3), while on a laptop the crossover is near its cache's size
# (about 10 MB of a 12 MB cache)
MAX_STATE_BYTES = 6 * 2 ** 20


def last_level_cache_bytes():
    """The size of the largest CPU cache (bytes): Linux's /sys, macOS's
    sysctl, else DEFAULT_CACHE_BYTES."""
    import glob
    import subprocess
    import sys
    best = 0
    for d in glob.glob("/sys/devices/system/cpu/cpu0/cache/index*"):
        try:
            with open(f"{d}/type") as fh:
                if fh.read().strip() == "Instruction":
                    continue
            with open(f"{d}/size") as fh:
                text = fh.read().strip().upper()
        except OSError:
            continue
        mult = {"K": 2 ** 10, "M": 2 ** 20, "G": 2 ** 30}.get(text[-1:], 1)
        try:
            best = max(best, int(text.rstrip("KMG")) * mult)
        except ValueError:
            continue
    if not best and sys.platform == "darwin":
        for key in ("hw.l3cachesize", "hw.perflevel0.l2cachesize", "hw.l2cachesize"):
            try:
                v = int(subprocess.run(["sysctl", "-n", key], capture_output=True,
                                       text=True, timeout=5).stdout.strip() or 0)
            except (OSError, ValueError, subprocess.SubprocessError):
                v = 0
            if v > 0:
                best = v
                break
    return best or DEFAULT_CACHE_BYTES


def fits_cache(ld):
    """Whether one model's per-row state (the working residual and the
    probabilities its curvature is at, rows x levels each) fits in the
    last-level cache, up to MAX_STATE_BYTES. Coordinate descent reads a row's
    state once for every design column it is in, so past the cache every read
    goes to memory, and the streamed solver, which reads the rows in order, is
    faster."""
    return state_bytes(ld) <= min(last_level_cache_bytes(), MAX_STATE_BYTES)


def state_bytes(ld):
    """One model's per-row state: 16 bytes per row and outcome level."""
    return 2 * ld.n_obs * len(ld.levels) * 8


def memory_gb(ld, n_models):
    """About the memory the in-memory solver needs: the sparse design
    (values and row indices) and, per row, the outcome, weights, group and
    split, the models' weights, and one model's linear predictors,
    probabilities and their changes."""
    n = ld.n_obs
    nnz = float(np.sum(ld.x_nonzero)) * n
    J = len(ld.levels)
    return (nnz * 16 + n * 32 + n * 8 * n_models + n * J * 8 * 5) / 1e9
