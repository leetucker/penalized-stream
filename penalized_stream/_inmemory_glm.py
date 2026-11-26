"""The in-memory solver for the penalized logit, probit and Poisson model
(``solver="in_memory"``): the rows held in memory as a sparse design, and
each penalty's fit by coordinate descent over them (Friedman, Hastie and
Tibshirani 2010), in place of the streamed passes' information matrices.

This is the multinomial logit's in-memory solver (`_inmemory`) with one
linear predictor. Each outer iteration takes the Newton quadratic of the
log-likelihood in the linear predictor -- per row the score r_i and the
information h_i, hdfe-stream's (`row_terms`: the expected information, so
Fisher scoring's for the probit) -- and minimizes it, plus the penalty, by
coordinate descent over the design's columns and the group effects. A
working residual r_i - h_i deta_i is kept up to date as coordinates move,
so an update costs the column's nonzeros; each column's curvature,
sum_i x_ic^2 h_i, is formed in one pass over its rows and reused for up to
MAX_STALE outer iterations. Without a fixed effect the columns are centered
implicitly (0/1 indicators and an intercept slow coordinate descent to a
crawl), which keeps the design sparse; with a fixed effect, within its
groups, which also decouples the columns from the group effects. The outer
and inner iterations share one tolerance (an inexact proximal Newton method,
Lee, Sun and Saunders 2014); every ANDERSON + 1 iterations the iterates are
extrapolated (Anderson acceleration, safeguarded as in Bertrand and Massias
2021), and the extrapolated point is kept when it lowers the objective. A
step that raises the objective is halved.

Sources: as the multinomial solver's (`_inmemory`). The centering within
the fixed effect's groups is this package's: Frisch-Waugh-Lovell partialling
of the group indicators out of each column, weighted by the curvature and
done with per-group sums, so that the design stays sparse.

Why it is faster on short, wide designs: a streamed Newton step forms each
model's c x c information, about (nonzeros per row)^2 / 2 additions per row,
scattered over a matrix that at a thousand columns no longer stays in
cache, and then solves on it, at a cost of c^2 per sweep whatever the
number of rows; a coordinate-descent sweep over the rows costs only the
design's nonzeros. On a narrow design with many rows the rows' state no
longer stays in cache, and the streamed solver, which reads the rows in
order, wins again (`prefers_in_memory`).

The objective, the standardization, the path, the screening and the
cross-validation are the streamed solver's (`_logit`): this module replaces
only the per-penalty solve and the gradients, so the two solvers' fits agree
to the tolerance.
"""

from __future__ import annotations

import numba as nb
import numpy as np
from hdfe_stream.core.kernels_newton import LOGIT, POISSON, PROBIT, row_terms

from ._inmemory import ANDERSON, MAX_STALE, _column_groups

FAMILIES = {"logit": LOGIT, "probit": PROBIT, "poisson": POISSON}
# the largest change in a group effect a step starts from (as the streamed solver's)
MAX_EFFECT_STEP = 5.0


@nb.njit(cache=True)
def _eta(indptr, indices, values, b, a, f, w, n):
    """The linear predictor of the rows with weight (the others 0)."""
    k = b.shape[0]
    eta = np.zeros(n)
    for i in range(n):
        if w[i] > 0.0:
            eta[i] = a[f[i]]
    for c in range(k):
        bc = b[c]
        if bc == 0.0:
            continue
        for t in range(indptr[c], indptr[c + 1]):
            eta[indices[t]] += values[t] * bc
    return eta


@nb.njit(cache=True, inline="always", error_model="numpy")
def _terms(family, yi, eta):
    """As `row_terms`, without the Poisson log-likelihood's constant
    -log(y!), which every comparison inside a solve cancels (and whose
    lgamma would otherwise be most of the row's cost)."""
    if family == POISSON:
        mu = np.exp(eta)
        return yi * eta - mu, yi - mu, mu
    return row_terms(family, yi, eta)


@nb.njit(cache=True)
def _loglik(family, y, w, eta):
    """Sum w loglik over the rows with weight, less the Poisson constant."""
    ll = 0.0
    for i in range(y.shape[0]):
        if w[i] > 0.0:
            li, _, _ = _terms(family, y[i], eta[i])
            ll += w[i] * li
    return ll


@nb.njit(cache=True)
def _loglik_terms(family, y, w, eta, rt, ht):
    """As `_loglik`, keeping each row's score and information (unweighted)
    in rt and ht, for the next iteration if the point is accepted."""
    ll = 0.0
    for i in range(y.shape[0]):
        if w[i] > 0.0:
            li, ri, hi = _terms(family, y[i], eta[i])
            ll += w[i] * li
            rt[i] = ri
            ht[i] = hi
    return ll


@nb.njit(cache=True)
def _penalty(b, pen, s, pf, lam, l1):
    out = 0.0
    for c in range(b.shape[0]):
        if pen[c] and b[c] != 0.0:
            z = b[c] * s[c]
            out += pf[c] * (l1 * abs(z) + (1.0 - l1) / 2.0 * z * z)
    return lam * out


@nb.njit(cache=True, inline="always")
def _quadratic(r0, rho, hc, f, ogs, og, Wm, n):
    """The Newton quadratic in the centered columns, at the coefficients
    whose working residual is rho (r0 at the iteration's start): with
    deta_i = (r0_i - rho_i) / h_i the rows' change from the columns and
    ogs_g - og_g their groups' centering shift, -sum r0 dt + 1/2 sum h dt^2
    over dt the centered change, per unit of weight."""
    q = 0.0
    for i in range(n):
        h = hc[i]
        if h > 0.0:
            g = f[i]
            dt = (r0[i] - rho[i]) / h - (ogs[g] - og[g])
            q += -r0[i] * dt + 0.5 * h * dt * dt
    return q / Wm


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _glm_solve(family, indptr, indices, values, y, w, f, has_fe, b, a, pen, s, pf, cols,
               lam, l1, Wm, tol, inner_tol, max_outer):
    """Model state b (k coefficients) and a (G effects: the intercept
    without a fixed effect) to the minimum at `lam` over the columns `cols`
    (the others held), w the model's row weights (0 off its rows): returns
    the outer iterations and the inner sweeps.

    The columns are centered implicitly within the groups (without a fixed
    effect, the one group the intercept is), each on its group means
    weighted by the curvature, m_gc = sum_g x h / sum_g h: so centered, a
    column is orthogonal to the groups' indicators, each group's effect
    takes its exact step once per outer iteration, and the columns'
    coordinate descent does not contend with the effects (as an intercept
    and 0/1 indicators, or a fixed effect and the indicators it overlaps,
    otherwise do). It needs, for each column, the groups its rows fall in
    and its sum x h in each, and for each group its total score R_g, its
    curvature W_g and T_g = sum_c (sum_g x_c h) db_c; a column's update then
    costs its nonzeros and its groups."""
    n = y.shape[0]
    k = b.shape[0]
    G = a.shape[0]
    cgp, cgg = _column_groups(indptr, indices, f, w, cols, k, G)
    cgS = np.zeros(cgg.shape[0])      # each (column, group)'s sum x h
    cgm = np.zeros(cgg.shape[0])      # and its mean, sum x h / W_g
    pos = np.zeros(G, np.int64)
    eta = _eta(indptr, indices, values, b, a, f, w, n)
    obj = -_loglik(family, y, w, eta) / Wm + _penalty(b, pen, s, pf, lam, l1)
    r = np.zeros(n)
    hc = np.zeros(n)               # the information the curvature is at
    Q = np.zeros(k)                # each column's curvature (centered, standardized, per weight)
    valid = np.zeros(k, np.bool_)  # the columns whose curvature is at hc
    Wg = np.zeros(G)
    Rg = np.zeros(G)
    Tg = np.zeros(G)
    og = np.zeros(G)               # each group's effect's change
    gfree = np.zeros(G, np.bool_)
    stale = 0
    last_step = 1.0
    HB = np.zeros((ANDERSON + 1, k))
    HA = np.zeros((ANDERSON + 1, G))
    nh = 0
    deta = np.zeros(n)
    et = np.zeros(n)
    # the inner extrapolation's history (the columns' coefficients after each
    # sweep) and its trial point
    nc = cols.shape[0]
    HI = np.zeros((ANDERSON + 1, nc))
    be = np.zeros(nc)
    bt_e = b.copy()
    r0 = np.zeros(n)
    rho_e = np.zeros(n)
    ogs = np.zeros(G)
    og_e = np.zeros(G)
    og_prev = np.zeros(G)
    Tg_e = np.zeros(G)
    nhi = 0
    # each row's score and information at eta, when the line search has
    # already computed them there, and its buffers for a trial point
    rcur = np.zeros(n)
    hcur = np.zeros(n)
    rtry = np.zeros(n)
    htry = np.zeros(n)
    have = False
    outer = 0
    sweeps = 0
    # an inexact Newton iteration: each quadratic solved only as accurately as
    # the iteration's progress warrants, stopping after a step solved to
    # inner_tol
    itol = tol
    for _ in range(max_outer):
        outer += 1
        tight = itol <= inner_tol
        b0 = b.copy()
        a0 = a.copy()
        refresh = outer == 1 or stale >= MAX_STALE or last_step < 1.0
        stale = 0 if refresh else stale + 1
        # the score at eta (the working residual starts there) and each
        # group's total, and on a refresh the information the curvature is
        # formed at
        Rg[:] = 0.0
        for i in range(n):
            wi = w[i]
            if wi > 0.0:
                if have:
                    ri, hi = rcur[i], hcur[i]
                else:
                    _, ri, hi = _terms(family, y[i], eta[i])
                r[i] = wi * ri
                Rg[f[i]] += r[i]
                if refresh:
                    hc[i] = wi * hi
            else:
                r[i] = 0.0
                hc[i] = 0.0
        if refresh:
            valid[:] = False
            Wg[:] = 0.0
            for i in range(n):
                Wg[f[i]] += hc[i]
            for g in range(G):
                gfree[g] = Wg[g] > 0.0 and np.isfinite(a[g])
        # each active column's curvature, centered, and its groups' sums
        # x h, at hc, in one pass over its rows
        for ci in range(cols.shape[0]):
            c = cols[ci]
            if valid[c]:
                continue
            valid[c] = True
            for idx in range(cgp[c], cgp[c + 1]):
                pos[cgg[idx]] = idx
                cgS[idx] = 0.0
            hxx = 0.0
            for t in range(indptr[c], indptr[c + 1]):
                i = indices[t]
                if hc[i] == 0.0:
                    continue
                v = values[t] * hc[i]
                hxx += v * values[t]
                cgS[pos[f[i]]] += v
            for idx in range(cgp[c], cgp[c + 1]):
                g = cgg[idx]
                if gfree[g]:
                    cgm[idx] = cgS[idx] / Wg[g]
                    hxx -= cgS[idx] * cgm[idx]
                else:
                    cgm[idx] = 0.0
            Q[c] = max(hxx, 0.0) / (s[c] * s[c] * Wm)
        # the groups' effects: their exact step, which the centered columns
        # do not change
        for g in range(G):
            og[g] = Rg[g] / Wg[g] if gfree[g] else 0.0
            ogs[g] = og[g]
            Tg[g] = 0.0
        r0[:] = r
        nhi = 0
        # the inner problem: coordinate descent over the centered columns,
        # with Friedman, Hastie and Tibshirani's (2010) active-set strategy
        # -- a sweep over every column, then sweeps over the nonzero
        # (and unpenalized) ones only until they settle, then a full sweep
        # again, until a full sweep changes nothing
        full = True
        for _sweep in range(100_000):
            sweeps += 1
            dmax = 0.0
            og_prev[:] = og
            for ci in range(cols.shape[0]):
                c = cols[ci]
                if not full and b[c] == 0.0 and pen[c]:
                    continue
                hs = Q[c]
                gc = 0.0
                for t in range(indptr[c], indptr[c + 1]):
                    gc += values[t] * r[indices[t]]
                for idx in range(cgp[c], cgp[c + 1]):
                    g = cgg[idx]
                    gc -= cgm[idx] * (Rg[g] - Tg[g])
                sc = s[c]
                x0 = b[c] * sc
                z = gc / (sc * Wm) + hs * x0
                if pen[c]:
                    al = lam * l1 * pf[c]
                    den = hs + lam * (1.0 - l1) * pf[c]
                    if den <= 0.0:
                        continue
                    if z > al:
                        v = (z - al) / den
                    elif z < -al:
                        v = (z + al) / den
                    else:
                        v = 0.0
                else:
                    if hs <= 0.0:
                        continue
                    v = z / hs
                dz = v - x0
                if dz == 0.0:
                    continue
                q = hs * dz * dz
                if q > dmax:
                    dmax = q
                db = dz / sc
                for t in range(indptr[c], indptr[c + 1]):
                    i = indices[t]
                    r[i] -= hc[i] * values[t] * db
                for idx in range(cgp[c], cgp[c + 1]):
                    g = cgg[idx]
                    Tg[g] += cgS[idx] * db
                    og[g] -= cgm[idx] * db
                b[c] = v / sc
            # the effects' implied change over the sweep: the columns' small
            # changes can add up to a drift of the effects (a factor's
            # levels moving together), which coordinate descent is slow to
            # finish and which the sweep's test must count
            for g in range(G):
                if gfree[g]:
                    d = og[g] - og_prev[g]
                    v = Wg[g] / Wm * d * d
                    if v > dmax:
                        dmax = v
            if dmax < itol:
                if full:
                    break
                full = True
                continue
            full = False
            # Anderson extrapolation of the sweeps (Bertrand and Massias
            # 2021): on the quadratic, coordinate descent converges linearly
            # along a few directions; every ANDERSON + 1 sweeps, extrapolate
            # the columns' coefficients, kept if the quadratic is lower
            for ci in range(nc):
                HI[nhi, ci] = b[cols[ci]]
            nhi += 1
            if nhi < ANDERSON + 1:
                continue
            nhi = 0
            Mi = np.zeros((ANDERSON, ANDERSON))
            for i_ in range(ANDERSON):
                for j_ in range(i_, ANDERSON):
                    acc = 0.0
                    for ci in range(nc):
                        acc += (HI[i_ + 1, ci] - HI[i_, ci]) * (HI[j_ + 1, ci] - HI[j_, ci])
                    Mi[i_, j_] = acc
                    Mi[j_, i_] = acc
            tr = 0.0
            for i_ in range(ANDERSON):
                tr += Mi[i_, i_]
            if not tr > 0.0:
                continue
            for i_ in range(ANDERSON):
                Mi[i_, i_] += 1e-10 * tr
            z = np.linalg.solve(Mi, np.ones(ANDERSON))
            zs = np.sum(z)
            if zs == 0.0 or not np.all(np.isfinite(z)):
                continue
            cw = z / zs
            # the extrapolated coefficients' working residual, centering
            # shifts and T, from the iteration's start
            for ci in range(nc):
                acc = 0.0
                for i_ in range(ANDERSON):
                    acc += cw[i_] * HI[i_ + 1, ci]
                be[ci] = acc
            for i in range(n):
                rho_e[i] = r0[i]
            for g in range(G):
                og_e[g] = ogs[g]
                Tg_e[g] = 0.0
            for ci in range(nc):
                c = cols[ci]
                dbc = be[ci] - b0[c]
                if dbc == 0.0:
                    continue
                for t in range(indptr[c], indptr[c + 1]):
                    i = indices[t]
                    rho_e[i] -= hc[i] * values[t] * dbc
                for idx in range(cgp[c], cgp[c + 1]):
                    g = cgg[idx]
                    Tg_e[g] += cgS[idx] * dbc
                    og_e[g] -= cgm[idx] * dbc
            for ci in range(nc):
                bt_e[cols[ci]] = be[ci]
            q_e = (_quadratic(r0, rho_e, hc, f, ogs, og_e, Wm, n)
                   + _penalty(bt_e, pen, s, pf, lam, l1))
            q_c = _quadratic(r0, r, hc, f, ogs, og, Wm, n) + _penalty(b, pen, s, pf, lam, l1)
            if np.isfinite(q_e) and q_e < q_c:
                for ci in range(nc):
                    b[cols[ci]] = be[ci]
                r[:] = rho_e
                og[:] = og_e
                Tg[:] = Tg_e
        # the step, and its size weighted by the curvature (the streamed
        # solver's test)
        crit = 0.0
        big = 0.0
        for g in range(G):
            if gfree[g]:
                a[g] = a0[g] + og[g]
                crit = max(crit, Wg[g] / Wm * og[g] * og[g])
                if abs(og[g]) > big:
                    big = abs(og[g])
        for i in range(n):
            deta[i] = og[f[i]] if w[i] > 0.0 else 0.0
        for c in range(k):
            dbc = b[c] - b0[c]
            if dbc == 0.0:
                continue
            crit = max(crit, Q[c] * (dbc * s[c]) ** 2)
            for t in range(indptr[c], indptr[c + 1]):
                deta[indices[t]] += values[t] * dbc
        # a trust region for the group effects, then halve a step that raises
        # the objective
        t0 = MAX_EFFECT_STEP / big if has_fe and big > MAX_EFFECT_STEP else 1.0
        step = t0
        accepted = False
        for _h in range(40):
            for i in range(n):
                et[i] = eta[i] + step * deta[i]
            bt = b0 + step * (b - b0)
            on = (-_loglik_terms(family, y, w, et, rtry, htry) / Wm
                  + _penalty(bt, pen, s, pf, lam, l1))
            if np.isfinite(on) and (on <= obj + 1e-12 * (1.0 + abs(obj))
                                    or (crit * step * step < tol and t0 == 1.0)):
                for g in range(G):
                    if gfree[g]:
                        a[g] = a0[g] + step * og[g]
                b[:] = bt
                eta[:] = et
                obj = on
                rcur, rtry = rtry, rcur
                hcur, htry = htry, hcur
                have = True
                accepted = True
                break
            step /= 2.0
        if not accepted:
            b[:] = b0
            a[:] = a0
            break
        last_step = step
        # converged: the full step, solved tightly, is below the tolerance
        if crit < tol and t0 == 1.0 and tight:
            break
        itol = max(inner_tol, min(tol, 0.01 * crit))
        # Anderson extrapolation of the iterates (Bertrand and Massias 2021),
        # kept only if it lowers the objective
        HB[nh] = b
        HA[nh] = a
        nh += 1
        if nh == ANDERSON + 1:
            nh = 0
            M = np.zeros((ANDERSON, ANDERSON))
            for i_ in range(ANDERSON):
                for j_ in range(i_, ANDERSON):
                    acc = 0.0
                    for c in range(k):
                        acc += (HB[i_ + 1, c] - HB[i_, c]) * (HB[j_ + 1, c] - HB[j_, c])
                    for g in range(G):
                        if gfree[g]:
                            acc += (HA[i_ + 1, g] - HA[i_, g]) * (HA[j_ + 1, g] - HA[j_, g])
                    M[i_, j_] = acc
                    M[j_, i_] = acc
            tr = 0.0
            for i_ in range(ANDERSON):
                tr += M[i_, i_]
            if tr > 0.0:
                for i_ in range(ANDERSON):
                    M[i_, i_] += 1e-10 * tr
                z = np.linalg.solve(M, np.ones(ANDERSON))
                zs = np.sum(z)
                if zs != 0.0 and np.all(np.isfinite(z)):
                    cw = z / zs
                    be = np.zeros(k)
                    ae = a.copy()
                    for i_ in range(ANDERSON):
                        be += cw[i_] * HB[i_ + 1]
                    for g in range(G):
                        if gfree[g]:
                            acc = 0.0
                            for i_ in range(ANDERSON):
                                acc += cw[i_] * HA[i_ + 1, g]
                            ae[g] = acc
                    ee = _eta(indptr, indices, values, be, ae, f, w, n)
                    one = -_loglik(family, y, w, ee) / Wm + _penalty(be, pen, s, pf, lam, l1)
                    if np.isfinite(one) and one < obj:
                        b[:] = be
                        a[:] = ae
                        eta[:] = ee
                        obj = one
                        have = False
    return outer, sweeps


@nb.njit(cache=True, error_model="numpy")
def _null_diagonals(family, indptr, indices, values, y, w, f, b, a, G):
    """At b, a (the null fit): each column's information, sum x^2 h, and its
    information with the group effects profiled out, sum x^2 h -
    sum_g (sum_g x h)^2 / W_g -- the diagonals of the streamed pass's
    information and profiled information, which say which columns have
    variation left after the effects."""
    n = y.shape[0]
    k = indptr.shape[0] - 1
    eta = _eta(indptr, indices, values, b, a, f, w, n)
    h = np.zeros(n)
    Wg = np.zeros(G)
    for i in range(n):
        if w[i] > 0.0 and np.isfinite(eta[i]):
            _, _, hi = row_terms(family, y[i], eta[i])
            h[i] = w[i] * hi
            Wg[f[i]] += h[i]
    Hd = np.zeros(k)
    Cd = np.zeros(k)
    acc = np.zeros(G)
    touched = np.zeros(G, np.int64)
    for c in range(k):
        nt = 0
        hxx = 0.0
        for t in range(indptr[c], indptr[c + 1]):
            i = indices[t]
            if h[i] == 0.0:
                continue
            v = values[t] * h[i]
            hxx += v * values[t]
            g = f[i]
            if acc[g] == 0.0:
                touched[nt] = g
                nt += 1
            acc[g] += v
        prof = hxx
        for j in range(nt):
            g = touched[j]
            if Wg[g] > 0.0:
                prof -= acc[g] * acc[g] / Wg[g]
            acc[g] = 0.0
        Hd[c] = hxx
        Cd[c] = prof
    return Hd, Cd


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _glm_scores(family, indptr, indices, values, y, w_model, w_all, f, split, S, b, a):
    """At b, a: the log-likelihood's gradient in b over the model's rows
    (weights w_model), and each split's log-likelihood over every row with a
    finite linear predictor (the rows' own weights w_all), as a streamed
    pass gives them."""
    n = y.shape[0]
    k = b.shape[0]
    eta = _eta(indptr, indices, values, b, a, f, w_all, n)
    rs = np.zeros(n)
    ll = np.zeros(S)
    for i in range(n):
        if w_all[i] <= 0.0 or not np.isfinite(eta[i]):
            continue
        li, ri, _ = row_terms(family, y[i], eta[i])
        ll[split[i]] += w_all[i] * li
        rs[i] = w_model[i] * ri
    grad = np.zeros(k)
    for c in range(k):
        acc = 0.0
        for t in range(indptr[c], indptr[c + 1]):
            acc += values[t] * rs[indices[t]]
        grad[c] = acc
    return grad, ll


class GLMRows:
    """The stored rows of a `GLMDesign` as a sparse design (CSC: indptr,
    indices, values), with the outcome, weights, groups and splits."""

    def __init__(self, ld):
        import scipy.sparse as sp
        parts, ys, ws, fs, ss = [], [], [], [], []
        for X, y, w, f, s in ld.rows():
            parts.append(sp.csr_matrix(np.asarray(X, np.float64)))
            ys.append(np.asarray(y, np.float64))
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


# the most rows the in-memory solver is chosen for on a narrow design, and the
# number of covariates from which it is chosen at any number of rows.
# Measured (5-fold cross-validation): on 150 to 270 covariates the solvers
# cross over at about 400,000 to 500,000 rows on an 8-core laptop and at about
# 150,000 to 200,000 on a 16-vCPU server (whose threads speed the streamed
# solver's passes; the in-memory solver runs one thread per model), where
# coordinate descent over the rows, which reads each row's state once per
# column it is in, no longer stays in cache and the streamed solver's passes
# are cheap; on about 1,000 covariates the in-memory solver was 17 to 130
# times faster from 10,000 rows to 100,000, where each model's information,
# c x c, no longer fits in a core's cache and its solves cost c^2 per sweep.
# The cutoff is between the two machines' crossovers: at most about 20% from
# the faster solver on either.
MAX_ROWS = 200_000
WIDE_COLUMNS = 512


def prefers_in_memory(ld):
    """Whether the in-memory solver should be the faster: on a wide design
    (at least WIDE_COLUMNS covariates), or on at most MAX_ROWS rows."""
    return len(ld.names) >= WIDE_COLUMNS or ld.n_obs <= MAX_ROWS


def memory_gb(ld, n_models):
    """About the memory the in-memory solver needs: the sparse design
    (values and row indices) and, per row, the outcome, weights, group and
    split, the models' weights, and each model's linear predictor, working
    residual, information and step (the models run at once)."""
    n = ld.n_obs
    nnz = float(np.sum(ld.x_nonzero)) * n
    return (nnz * 16 + n * 32 + n * 8 * n_models * 7) / 1e9
