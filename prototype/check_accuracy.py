"""Accuracy checks for the prototype.

1. The fold Grams equal X'X computed directly.
2. The held-out error from a fold's Gram equals the error from its rows' residuals.
3. The elastic-net path equals scikit-learn's ElasticNet on standardized X.
4. The lasso path and the CV curve equal glmnet's (same lambdas, same folds).
5. Cluster folds keep each cluster in one fold.
"""

import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pyarrow as pa

sys.path.insert(0, os.path.dirname(__file__))
import pstream  # noqa: E402
import simulate  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from r_config import r_environment, rscript_command  # noqa: E402

failures = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.2e} (tol {tol:.0e})")
    if not ok:
        failures.append(name)


def fold_ids(n, K, seed=0, key=None):
    salt = pstream._mix64(np.array([seed], dtype=np.uint64))[0]
    key = np.arange(n, dtype=np.uint64) if key is None else key.astype(np.uint64)
    return (pstream._mix64(key ^ salt) % np.uint64(K)).astype(int)


def main():
    tmp = tempfile.mkdtemp(prefix="pstream_check_")
    n, k, K = 20_000, 30, 5
    names = simulate.write(tmp, n, k, seed=1, chunk=7_000, files=3)   # 3 files, odd chunks
    table = pa.concat_tables(
        [pa.parquet.read_table(os.path.join(tmp, f)) for f in sorted(os.listdir(tmp))])
    X = np.column_stack([table[nm].to_numpy() for nm in names])
    y = table["y"].to_numpy()
    folds = fold_ids(n, K)

    fg = pstream.fold_grams(os.path.join(tmp, "*.parquet"), "y", names,
                            n_folds=K, batch_rows=3_001)

    # 1. Gram
    Z = np.column_stack([np.ones(n), X - fg.shift[1:k + 1], y - fg.shift[k + 1]])
    err = max(np.abs(fg.grams[f] - Z[folds == f].T @ Z[folds == f]).max()
              / np.abs(Z[folds == f].T @ Z[folds == f]).max() for f in range(K))
    check("fold Grams equal X'X by fold", err, 1e-13)

    # 2. held-out error, and 3. path vs scikit-learn
    from sklearn.linear_model import ElasticNet, enet_path  # noqa: F401
    for l1_ratio in (1.0, 0.5):
        res = pstream.path_cv(fg, l1_ratio=l1_ratio, n_lambdas=60, tol=1e-22)
        f = 2
        beta, b0s, _ = pstream._fit(fg.training(f), res.lambdas, l1_ratio, 1e-22, 10**7)
        b0 = b0s + fg.shift[k + 1] - beta @ fg.shift[1:k + 1]
        rows = folds == f
        sse_direct = (((y[rows, None] - b0[None, :] - X[rows] @ beta.T)) ** 2).sum(axis=0)
        sse_gram = pstream._holdout_sse(fg.grams[f], beta, b0s)
        check(f"held-out SSE from Gram (l1_ratio={l1_ratio})",
              np.abs(sse_gram - sse_direct).max() / sse_direct.max(), 1e-10)

        mu, sd = X.mean(0), X.std(0)
        Xt = (X - mu) / sd
        worst = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for li in range(0, 60, 7):
                m = ElasticNet(alpha=res.lambdas[li], l1_ratio=l1_ratio, tol=1e-16,
                               max_iter=100_000).fit(Xt, y)
                b_sk = m.coef_ / sd
                worst = max(worst, np.abs(b_sk - res.coef_path[li]).max()
                            / max(1.0, np.abs(b_sk).max()))
        check(f"path vs scikit-learn ElasticNet (l1_ratio={l1_ratio})", worst, 1e-8)

    # 4. glmnet: lasso path and cv curve with the same folds
    res = pstream.path_cv(fg, l1_ratio=1.0, n_lambdas=100, tol=1e-22)
    csv = os.path.join(tmp, "data.csv")
    np.savetxt(csv, np.column_stack([y, folds + 1, X]), delimiter=",")
    np.savetxt(os.path.join(tmp, "lambdas.csv"), res.lambdas)
    r_script = f"""
suppressMessages(library(glmnet))
d <- as.matrix(read.csv("{csv}", header=FALSE))
y <- d[,1]; foldid <- d[,2]; X <- d[,-(1:2)]
lam <- scan("{tmp}/lambdas.csv", quiet=TRUE)
fit <- glmnet(X, y, lambda=lam, control=list(thresh=1e-18, maxit=1e7))
cv <- cv.glmnet(X, y, lambda=lam, foldid=foldid, control=list(thresh=1e-18, maxit=1e7))
write.csv(as.matrix(t(coef(fit))), "{tmp}/glmnet_coef.csv", row.names=FALSE)
write.csv(data.frame(cvm=cv$cvm, cvsd=cv$cvsd, lmin=cv$lambda.min, l1se=cv$lambda.1se),
          "{tmp}/glmnet_cv.csv", row.names=FALSE)
"""
    rfile = os.path.join(tmp, "check.R")
    with open(rfile, "w") as fh:
        fh.write(r_script)
    command = rscript_command()
    if command is None:
        raise SystemExit("R is not available: see r_config.example.toml")
    subprocess.run([*command, rfile], check=True, env=r_environment())
    gc = np.loadtxt(os.path.join(tmp, "glmnet_coef.csv"), delimiter=",", skiprows=1)
    check("lasso intercepts vs glmnet",
          np.abs(gc[:, 0] - res.intercept_path).max() / np.abs(gc[:, 0]).max(), 1e-8)
    check("lasso path vs glmnet",
          np.abs(gc[:, 1:] - res.coef_path).max() / np.abs(gc[:, 1:]).max(), 1e-8)
    cvd = np.genfromtxt(os.path.join(tmp, "glmnet_cv.csv"), delimiter=",", names=True)
    check("CV mean squared error vs cv.glmnet",
          np.abs(cvd["cvm"] - res.cv_mean).max() / cvd["cvm"].max(), 1e-8)
    check("CV standard error vs cv.glmnet",
          np.abs(cvd["cvsd"] - res.cv_sd).max() / cvd["cvsd"].max(), 1e-6)
    check("lambda.min and lambda.1se vs cv.glmnet",
          max(abs(cvd["lmin"][0] - res.lambda_min) / res.lambda_min,
              abs(cvd["l1se"][0] - res.lambda_1se) / res.lambda_1se), 1e-12)

    # 5. cluster folds
    fgc = pstream.fold_grams(os.path.join(tmp, "*.parquet"), "y", names, n_folds=K,
                             fold_by="cluster", batch_rows=3_001)
    cl = table["cluster"].to_numpy()
    fc = fold_ids(n, K, key=cl)
    per_cluster = {c: set(fc[cl == c]) for c in np.unique(cl)}
    check("clusters split across folds", sum(len(s) > 1 for s in per_cluster.values()), 0)
    counts = np.bincount(fc, minlength=K)
    check("cluster fold sizes match", np.abs(fgc.counts - counts).max(), 0)

    truth = simulate.true_coefficients(k)
    print("selected at lambda.1se:", res.selected("1se"))
    print("true nonzero:", [names[j] for j in np.flatnonzero(truth)])
    print(json.dumps({"failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
