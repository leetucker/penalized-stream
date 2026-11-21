"""One benchmark run: a 5-fold cross-validated lasso path of 100 penalties.

    python bench_one.py TOOL DATA_DIR

Prints one JSON line. Run it under /usr/bin/time -v for peak memory: each
run is its own process. For the in-memory tools, ``load`` is reading the
Parquet into a NumPy array and ``fit`` is the fit alone; for pstream the
fit reads the Parquet itself, so ``load`` is 0 and ``fit`` includes the read.
All tools: 5 folds, 100 penalties down to 1e-4 of the largest, covariates
standardized.
"""

import glob
import json
import os
import sys
import time
import warnings

import numpy as np

tool, data_dir = sys.argv[1], sys.argv[2]
k = int(data_dir.rstrip("/").split("_k")[1])
names = [f"x{j}" for j in range(k)]
files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))


def load():
    import pyarrow.parquet as pq
    tables = [pq.read_table(f, columns=names + ["y"]) for f in files]
    n = sum(t.num_rows for t in tables)
    X = np.empty((n, k), order="F")
    y = np.empty(n)
    r = 0
    for t in tables:
        m = t.num_rows
        for j, nm in enumerate(names):
            X[r:r + m, j] = t[nm].to_numpy()
        y[r:r + m] = t["y"].to_numpy()
        r += m
    return X, y


out = {"tool": tool, "data": os.path.basename(data_dir.rstrip("/"))}
if tool == "pstream":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pstream
    pstream.lasso_cv(files[:1], "y", names[:3], n_lambdas=3)   # compile outside the timing
    t = time.perf_counter()
    res = pstream.lasso_cv(os.path.join(data_dir, "*.parquet"), "y", names)
    out.update(load=0.0, fit=time.perf_counter() - t, n_selected=len(res.selected("min")),
               detail={k_: (round(v, 3) if isinstance(v, float) else v)
                       for k_, v in res.timings.items()})
else:
    t = time.perf_counter()
    X, y = load()
    X -= X.mean(axis=0)
    X /= X.std(axis=0)
    out["load"] = time.perf_counter() - t
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tool == "sklearn":
            from sklearn.linear_model import LassoCV
            t = time.perf_counter()
            m = LassoCV(cv=5, alphas=100, eps=1e-4, copy_X=False).fit(X, y)
            out["fit"] = time.perf_counter() - t
            out["n_selected"] = int((m.coef_ != 0).sum())
        elif tool == "glum":
            from glum import GeneralizedLinearRegressorCV
            t = time.perf_counter()
            m = GeneralizedLinearRegressorCV(family="normal", l1_ratio=1.0, n_alphas=100,
                                             min_alpha_ratio=1e-4, cv=5,
                                             copy_X=False).fit(X, y)
            out["fit"] = time.perf_counter() - t
            out["n_selected"] = int((m.coef_ != 0).sum())
        else:
            raise SystemExit(f"unknown tool {tool}")
print(json.dumps(out))
