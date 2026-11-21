"""Prototype: a lasso logit by proximal Newton, with no fixed effect or with
one (profiled out exactly), reusing the linear solver's coordinate descent.

Each outer step is one pass over the rows (here in chunks, as a stream would
read them) that accumulates the gradient and the information at the current
coefficients. The step minimizes the quadratic model plus the penalty,

    1/2 b'H b - (H b~ - g)'b + lam |b|_1,

which is `enet_path` with C = H and c = H b~ - g. With one fixed effect, H
has an arrow shape (a diagonal block for the group intercepts), and the
intercepts are profiled out of the quadratic exactly (a Schur complement), so
the inner problem is k x k whatever the number of groups. The intercepts then
take their exact step given the new b.

Compared with glmnet (binomial, same lambdas, standardize = FALSE; with the
fixed effect as unpenalized dummies).

    python prototype/logit_lasso.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from penalized_stream._solver import enet_path  # noqa: E402
from r_config import r_environment, rscript_command  # noqa: E402

CHUNK = 4096


def simulate(n=20_000, k=30, n_groups=50, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X = X * rng.uniform(0.5, 2.0, k) + rng.uniform(-1, 1, k)
    beta = np.zeros(k)
    beta[[0, 3, 7, 12]] = [0.8, -0.5, 0.4, 0.3]
    g = rng.integers(0, n_groups, n)
    alpha = rng.normal(0, 0.8, n_groups)
    eta = -0.3 + alpha[g] + (X - X.mean(0)) @ beta
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    return X, y, g


class Logit:
    """The pass and the step; `g` is None without the fixed effect."""

    def __init__(self, X, y, g=None):
        self.X, self.y, self.n = X, y, len(y)
        if g is not None:
            # groups whose outcome never varies have intercepts at +-infinity:
            # drop them (as fixest and logit-stream do)
            G = int(g.max()) + 1
            m = np.bincount(g, y, G) / np.maximum(np.bincount(g, minlength=G), 1)
            keep = (m > 0) & (m < 1)
            rows = keep[g]
            remap = np.cumsum(keep) - 1
            self.X, self.y, g = X[rows], y[rows], remap[g[rows]]
            self.n, self.G = int(rows.sum()), int(keep.sum())
        self.g = g
        self.passes = 0

    def pass_(self, b, a):
        """One pass: the objective, gradient and information at (b, a) (a:
        the intercept, or the group intercepts), all divided by n."""
        self.passes += 1
        k, n = self.X.shape[1], self.n
        fe = self.g is not None
        H = np.zeros((k, k))
        gb = np.zeros(k)
        D = np.zeros(self.G if fe else 1)
        A = np.zeros((len(D), k))
        ga = np.zeros(len(D))
        loss = 0.0
        for s in range(0, n, CHUNK):
            X = self.X[s:s + CHUNK]
            y = self.y[s:s + CHUNK]
            gi = self.g[s:s + CHUNK] if fe else np.zeros(len(y), dtype=np.int64)
            eta = X @ b + a[gi]
            p = 1 / (1 + np.exp(-eta))
            w = p * (1 - p)
            r = p - y                                     # d loss / d eta
            loss += np.sum(np.logaddexp(0, eta) - y * eta)
            Xw = X * w[:, None]
            H += X.T @ Xw
            gb += X.T @ r
            D += np.bincount(gi, w, len(D))
            ga += np.bincount(gi, r, len(D))
            np.add.at(A, gi, Xw)
        return loss / n, gb / n, H / n, D / n, A / n, ga / n

    def step(self, b, a, lam, moments, tol):
        """The penalized Newton step from the pass's moments."""
        _, gb, H, D, A, ga = moments
        AD = A / D[:, None]
        C = H - A.T @ AD                              # profiled information
        gp = gb - AD.T @ ga                           # profiled gradient
        c = C @ b - gp
        k = len(b)
        nb = enet_path(C, c, b, np.array([lam]), 1.0, np.ones(k), np.ones(k, dtype=np.bool_),
                       tol, 1_000_000)[0][0]
        db = nb - b
        da = -(ga + A @ db) / D
        return nb, a + da, float(np.max(np.r_[np.diag(C) * db ** 2, D * da ** 2]))


def fit_path(model, lambdas, tol=1e-12, inner_tol=1e-16, max_outer=100):
    """The path with warm starts; each lambda's outer steps to convergence,
    with step halving when the penalized objective rises."""
    k = model.X.shape[1]
    b = np.zeros(k)
    a = np.zeros(model.G if model.g is not None else 1)
    out_b, out_a, outer = [], [], []
    mom = model.pass_(b, a)
    for lam in lambdas:
        steps = 0
        while steps < max_outer:
            obj = mom[0] + lam * np.abs(b).sum()
            nb_, na_, crit = model.step(b, a, lam, mom, inner_tol)
            t = 1.0
            while True:
                tb, ta = b + t * (nb_ - b), a + t * (na_ - a)
                new = model.pass_(tb, ta)
                steps += 1
                if new[0] + lam * np.abs(tb).sum() <= obj + 1e-15 or t < 1e-4:
                    break
                t /= 2
            b, a, mom = tb, ta, new
            if crit * t * t < tol:
                break
        out_b.append(b.copy())
        out_a.append(a.copy())
        outer.append(steps)
    return np.array(out_b), np.array(out_a), outer


def lambda_path(model, n_lambdas=50, ratio=0.01):
    """lambda_max at the fit with every penalized coefficient zero."""
    k = model.X.shape[1]
    a = np.zeros(model.G if model.g is not None else 1)
    b = np.zeros(k)
    for _ in range(50):
        mom = model.pass_(b, a)
        b, a, crit = model.step(b, a, 1e10, mom, 1e-16)
        if crit < 1e-20:
            break
    mom = model.pass_(b, a)
    lmax = np.max(np.abs(mom[1] - (mom[4] / mom[3][:, None]).T @ mom[5]))
    return lmax * np.logspace(0, np.log10(ratio), n_lambdas)


def glmnet(X, y, g, lambdas, workdir):
    k = X.shape[1]
    fe = g is not None
    if fe:
        D = np.zeros((len(y), int(g.max()) + 1))
        D[np.arange(len(y)), g] = 1
        X = np.hstack([D, X])
    np.savetxt(workdir / "X.csv", X, delimiter=",")
    np.savetxt(workdir / "y.csv", y)
    p = X.shape[1]
    # glmnet rescales penalty factors to sum to the number of columns
    lam = lambdas * (k / p if fe else 1.0)
    np.savetxt(workdir / "lam.csv", lam)
    pf = "c(rep(0, ncol(X) - %d), rep(1, %d))" % (k, k) if fe else "rep(1, ncol(X))"
    script = f"""
suppressMessages(library(glmnet))
setwd("{workdir}")
X <- as.matrix(read.csv("X.csv", header = FALSE)); y <- scan("y.csv", quiet = TRUE)
lam <- scan("lam.csv", quiet = TRUE)
t0 <- proc.time()[["elapsed"]]
fit <- glmnet(X, y, family = "binomial", lambda = lam, standardize = FALSE,
              intercept = {"FALSE" if fe else "TRUE"}, penalty.factor = {pf},
              thresh = 1e-14, maxit = 1e7)
cat(proc.time()[["elapsed"]] - t0, "\\n", file = "time.txt")
B <- as.matrix(coef(fit))
write.table(t(B), "B.csv", sep = ",", row.names = FALSE, col.names = FALSE)
"""
    (workdir / "ref.R").write_text(script)
    out = subprocess.run([*rscript_command(), str(workdir / "ref.R")], capture_output=True,
                         text=True, env=r_environment())
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    B = np.loadtxt(workdir / "B.csv", delimiter=",")
    secs = float((workdir / "time.txt").read_text())
    if fe:                       # (intercept = 0, dummies, X)
        return B[:, -k:], B[:, 1:-k], secs
    return B[:, 1:], B[:, :1], secs


def main():
    X, y, g = simulate()
    for label, groups in (("no fixed effect", None), ("one fixed effect (50 groups)", g)):
        model = Logit(X, y, groups)
        lambdas = lambda_path(model)
        model.passes = 0
        t0 = time.perf_counter()
        B, A, outer = fit_path(model, lambdas)
        secs = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            RB, RA, rsecs = glmnet(model.X, model.y, model.g, lambdas, Path(tmp))
        if groups is None:
            A = A                                            # the intercept
        diff_b = np.max(np.abs(B - RB))
        diff_a = np.max(np.abs(A - RA))
        print(f"{label}: n = {model.n:,}, k = {X.shape[1]}, {len(lambdas)} lambdas")
        print(f"  max |b - glmnet| = {diff_b:.2e}, intercepts {diff_a:.2e}")
        print(f"  passes over the data: {model.passes} "
              f"({np.mean(outer):.1f} per lambda; max {max(outer)})")
        print(f"  time {secs:.2f}s (in memory, chunked); glmnet {rsecs:.2f}s")
        print(f"  nonzero along the path: {[int((b != 0).sum()) for b in B[::7]]}")


if __name__ == "__main__":
    main()
