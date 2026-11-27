"""How close each library's multinomial and ordered fits come to the exact
path at the benchmarks' tolerance, on the American Community Survey models of
acs_benchmark.py (class and schooling).

    python benchmarks/accuracy.py                      # 100,000 rows, both models
    python benchmarks/accuracy.py --model class 10000 100000

The same tolerance means different accuracy in different solvers: each stops
when its own test is met, and coordinate descent, which converges slowly on
correlated columns (a factor's indicators), meets a test on the size of its
steps further from the optimum than Newton's method does. So the timing
benchmark's settings are checked here by what they reach. For each model and
size:

    reference   penalized-stream's streamed solver at tol = 1e-12, the path
                on all the rows (no cross-validation) over its 100 penalties
    each library  the same path, at the same penalties, with the timing
                benchmark's settings (tol = TOL; glmnet's thresh = TOL and
                fdev = 0; ordinalNet's defaults and stopThresh = 0)

and the result is each library's deviance at each penalty against the
reference's: the largest and the median relative difference over the path,
written to results/accuracy.csv. The times are of the path alone, without the
cross-validation, and are not the benchmark's.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _harness import external_command  # noqa: E402
from acs_benchmark import (  # noqa: E402
    CLASS_LEVELS,
    FACTORS,
    OUTCOME,
    RESULTS_DIR,
    TOL,
    rhs,
    sample_path,
)

REFERENCE_TOL = 1e-12
LIBRARIES = {
    "class": {
        "penalized-stream (streaming)": ("ps", "streaming"),
        "penalized-stream (in memory)": ("ps", "in_memory"),
        "glmnet (R)": ("r", "glmnet"),
    },
    "schooling": {
        "penalized-stream (streaming)": ("ps", "streaming"),
        "ordinalNet (R)": ("r", "ordinalnet"),
    },
}
FAMILY = {"class": "multinomial", "schooling": "cumulative"}


def fit_ours(model, path, tol, solver, workdir):
    """The path on all the rows: (penalties, deviances, seconds)."""
    import penalized_stream as ps
    fml = f"{OUTCOME[model]} ~ {rhs(FACTORS[model])}"
    opts = dict(penalty="aic", tol=tol, solver=solver, workdir=str(workdir), verbose=False)
    t0 = time.perf_counter()
    if model == "class":
        fit = ps.lasso_mlogit_stream(fml, str(path), levels=CLASS_LEVELS, **opts)
    else:
        fit = ps.lasso_ologit_stream(fml, str(path), **opts)
    return np.asarray(fit.lambdas), np.asarray(fit.deviance), time.perf_counter() - t0


def fit_r(model, path, fit, lambdas, workdir):
    # ("lambda" is a Python keyword, so the spec's penalties go in by **)
    cmd = external_command("R", fit=fit, path=path, outcome=OUTCOME[model],
                           factors=FACTORS[model], family=FAMILY[model], nfolds=5,
                           workdir=workdir, grouped=False, check=[], tol=TOL,
                           **{"lambda": [float(v) for v in lambdas]})
    if cmd is None:
        return None
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[len("RESULT "):])
            return np.asarray(res["deviance"], float), float(res["t_fit"])
    raise RuntimeError(f"{fit} failed:\n{out.stderr[-2000:]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(LIBRARIES), action="append")
    ap.add_argument("sizes", nargs="*", type=int, default=[100_000])
    args = ap.parse_args(argv)
    out_path = RESULTS_DIR / "accuracy.csv"
    rows = []
    for model in args.model or list(LIBRARIES):
        for n in args.sizes:
            path = sample_path(model, n)
            workdir = RESULTS_DIR / "work" / f"accuracy_{model}_{n}"
            workdir.mkdir(parents=True, exist_ok=True)
            lam, ref, t_ref = fit_ours(model, path, REFERENCE_TOL, "streaming", workdir)
            print(f"{model} n={n}: reference {t_ref:.1f}s", flush=True)
            for label, (kind, how) in LIBRARIES[model].items():
                if kind == "ps":
                    lam_i, dev, t = fit_ours(model, path, TOL, how, workdir)
                    assert np.allclose(lam_i, lam, rtol=1e-12)
                else:
                    got = fit_r(model, path, how, lam, workdir)
                    if got is None:
                        print(f"  {label}: skipped (R is not installed)")
                        continue
                    dev, t = got
                L = min(len(dev), len(ref))
                err = np.abs(dev[:L] - ref[:L]) / ref[:L]
                # ordinalNet's tolerances test something else and keep their defaults
                tol = "default" if how == "ordinalnet" else TOL
                row = dict(model=model, n=n, configuration=label, tol=tol, penalties=L,
                           t_path=round(t, 3), max_rel_deviance_error=float(err.max()),
                           median_rel_deviance_error=float(np.median(err)))
                rows.append(row)
                print(f"  {label}: {t:.1f}s, deviance error max {err.max():.1e}, "
                      f"median {np.median(err):.1e} ({L} penalties)", flush=True)
    new = not out_path.exists()
    with open(out_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
