"""Time, peak memory and peak disk of penalized regressions on American
Community Survey microdata, against scikit-learn and R's glmnet, biglasso and
hdm, as the sample grows from 10,000 rows to the whole 2019-2023 ACS.

    python benchmarks/prepare_acs.py                    # the data, once
    python benchmarks/acs_benchmark.py                  # every model, default sizes
    python benchmarks/acs_benchmark.py --model wage 10000 100000
    python benchmarks/plot_benchmarks.py                # the figures

The data are the people aged 25 to 64 of the 2019-2023 ACS 5-year PUMS in a
random order (prepare_acs.py), so the first n rows with the outcome are a
random sample of n. Every predictor enters as a categorical (C(x), its lowest
level the reference), as they are codes. The models:

    wage        a lasso of the log hourly wage on every predictor, the job's
                included (about 2,000 columns; 5,885,502 workers), with the
                penalty chosen by 5-fold cross-validation over 100 penalties
                down to 1e-4 of the largest
    gap         post-double-selection for the gender wage gap: the effect of
                `female` on the log hourly wage, with the same predictors as
                candidate controls and the plug-in penalty (hdm's)
    employment  a lasso logit of employment on the predictors that do not
                describe a job, without the four widest (birthplace, language,
                ancestry, field of degree): 153 columns, 7,994,026 people,
                5-fold cross-validation over 100 penalties
    class       a lasso multinomial logit of the class of worker (private
                for-profit, private nonprofit, government, self-employed) of
                the 5,871,734 workers with a wage (not the unpaid family
                workers), on 16 predictors of a person, 5-fold cross-validation
                over 100 penalties; and with the grouped penalty
    schooling   a lasso ordered logit of educational attainment (less than
                high school, high school, some college, bachelor's, graduate
                degree) of the 7,994,026 people, on 18 predictors of a person
                that do not describe schooling, 5-fold cross-validation over
                100 penalties

plus, for penalized-stream only, the wage and gap models with the 2,462 PUMAs
absorbed as a fixed effect (a richer model). penalized-stream's multinomial
and ordered fits use the streamed solver, and the class model also the
in-memory one (solver="in_memory"), both at tol = TOL. The comparisons:

    scikit-learn  LassoCV and LogisticRegressionCV (L1, saga; multinomial for
                  the class model) on a sparse design (CSC), the columns
                  scaled to unit variance as penalized-stream and glmnet
                  standardize them, all CPUs for the folds (n_jobs=-1)
    glmnet (R)    cv.glmnet on a sparse design (Matrix), one thread; its
                  defaults, except for the class model (ungrouped and
                  grouped): thresh = TOL, penalized-stream's tolerance (the
                  same test), and every penalty fitted (fdev = 0, no early
                  end of the path)
    ordinalNet (R) ordinalNetTune, the parallel cumulative logit, on a dense
                  design; its tolerances (a different test) at their
                  defaults, every penalty fitted (stopThresh = 0)
    biglasso (R)  cv.biglasso on a file-backed design (bigmemory), every CPU
    hdm (R)       rlassoEffect, post-double-selection, on a dense design

Every library starts from a Parquet file of the n rows: those that need the
data in memory read it and build their design (timed as "read");
penalized-stream is given the path. Each configuration runs in its own
process (_harness.py). A configuration that fails, runs out of memory or
exceeds the timeout (an hour; three for the employment model) is not run at
larger sizes. The cross-validated fits use different folds in each library,
so their coefficients are not compared; the post-double-selection estimates
are (column max_abs_diff, against penalized-stream's).

Results go to benchmarks/results/acs.csv, one row per (model, size,
configuration).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from _harness import (
    DATA_DIR,
    RESULTS_DIR,
    external_command,
    external_missing,
    run_child,
    run_configs,
    write_machine_info,
)

SCRIPT = Path(__file__).resolve()
SOURCE = DATA_DIR / "acs_us_2023_5yr.parquet"
sys.path.insert(0, str(SCRIPT.parents[1] / "examples"))
from acs_data import PREDICTORS, WAGE_PREDICTORS  # noqa: E402

WIDE = ("birthplace", "language", "ancestry", "degree_field")
DISABILITY = ["hearing", "vision", "cognitive", "ambulatory", "self_care", "independent_living"]
FACTORS = {"wage": WAGE_PREDICTORS,
           "gap": [p for p in WAGE_PREDICTORS if p != "female"],
           "employment": [p for p in PREDICTORS if p not in WIDE],
           "class": ["age", "female", "race", "marital", "nativity", "citizen", "english",
                     "education", *DISABILITY, "military", "moved"],
           "schooling": ["age", "female", "race", "hispanic", "marital", "nativity", "citizen",
                         "entry_decade", "english", *DISABILITY, "military", "moved",
                         "gave_birth"]}
OUTCOME = {"wage": "log_wage", "gap": "log_wage", "employment": "employed",
           "class": "worker_group", "schooling": "attainment"}
# which rows: the workers with a wage, or everyone (and the two with an outcome
# made from a column: the class of worker's groups, educational attainment)
POPULATION = {"wage": "workers", "gap": "workers", "employment": "people",
              "class": "class_workers", "schooling": "schooling_people"}
TOTAL = {"workers": 5_885_502, "people": 7_994_026, "class_workers": 5_871_734,
         "schooling_people": 7_994_026}
# the class of worker (COW) in four groups (unpaid family workers, 8, left out),
# and educational attainment (SCHL) in five ordered levels
WORKER_GROUPS = {1: 0, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3}
CLASS_LEVELS = [0, 1, 2, 3]          # for-profit, nonprofit, government, self-employed


def rhs(names):
    return " + ".join(f"C({nm})" for nm in names)


CONFIGS = {
    "wage": {
        "penalized-stream": "ps",
        "penalized-stream (PUMA fixed effects)": "ps-fe",
        "scikit-learn (LassoCV, sparse)": "sk",
        "glmnet (R, sparse)": "r-glmnet",
        "biglasso (R, file-backed)": "r-biglasso",
    },
    "gap": {
        "penalized-stream": "ps",
        "penalized-stream (PUMA fixed effects)": "ps-fe",
        "hdm (R)": "r-hdm",
    },
    "employment": {
        "penalized-stream": "ps",
        "penalized-stream (in memory)": "ps-mem",
        "scikit-learn (LogisticRegressionCV, saga, sparse)": "sk",
        "glmnet (R, sparse)": "r-glmnet",
    },
    "class": {
        "penalized-stream": "ps",
        "penalized-stream (in memory)": "ps-mem",
        "penalized-stream (PUMA fixed effects)": "ps-fe",
        "penalized-stream (grouped)": "ps-grouped",
        "scikit-learn (LogisticRegressionCV, saga, sparse)": "sk",
        "glmnet (R, sparse)": "r-glmnet",
        "glmnet (R, sparse, grouped)": "r-glmnet-grouped",
    },
    "schooling": {
        "penalized-stream": "ps",
        "penalized-stream (PUMA fixed effects)": "ps-fe",
        "ordinalNet (R)": "r-ordinalnet",
    },
}
R_FITS = {"r-glmnet": "glmnet", "r-glmnet-grouped": "glmnet", "r-biglasso": "biglasso",
          "r-hdm": "rlassoEffect", "r-ordinalnet": "ordinalnet"}
OTHER_MODEL = {"ps-fe", "ps-grouped", "r-glmnet-grouped"}
REFERENCE = {"*": "penalized-stream", "penalized-stream (PUMA fixed effects)": None,
             "penalized-stream (grouped)": None, "glmnet (R, sparse, grouped)": None}
# the multinomial and ordered fits' convergence tolerance, for penalized-stream
# and for glmnet (its thresh, the same test); see accuracy.py for what each
# library's fit reaches with it
TOL = 1e-7
# the last two: every worker (the wage models), everyone (employment); a size
# above a model's population is that population, and is run once
DEFAULT_SIZES = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 5_885_502,
                 7_994_026]
# seconds per configuration: an hour, six for the penalized logit's model (its
# 100-penalty path reads the data about 330 times; scikit-learn's saga takes
# about four hours on everyone)
TIMEOUT_S = {"wage": 3600, "gap": 3600, "employment": 6 * 3600, "class": 6 * 3600,
             "schooling": 6 * 3600}
CHECK = {"gap": ["female"]}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def sample_path(model, n):
    """The first n rows of the model's population (all of it if n is at
    least its size), as a Parquet file."""
    import polars as pl
    if not SOURCE.exists():
        import prepare_acs
        prepare_acs.main([])
    population = POPULATION[model]
    n = min(n, TOTAL[population])
    path = DATA_DIR / f"acs_{population}_{n}.parquet"
    if not path.exists():
        lf = pl.scan_parquet(SOURCE)
        if population in ("workers", "class_workers"):
            lf = lf.filter(pl.col("log_wage").is_not_null())
        if population == "class_workers":
            lf = lf.filter(pl.col("worker_class").is_in(list(WORKER_GROUPS))).with_columns(
                pl.col("worker_class").replace_strict(WORKER_GROUPS, return_dtype=pl.Int8)
                .alias("worker_group"))
        if population == "schooling_people":
            s = pl.col("education")
            lf = lf.with_columns(pl.when(s <= 15).then(0).when(s <= 17).then(1)
                                 .when(s <= 20).then(2).when(s == 21).then(3).otherwise(4)
                                 .cast(pl.Int8).alias("attainment"))
        lf.head(n).sink_parquet(path, row_group_size=250_000)
    return path


def warmup_data(kind):
    model = kind.split(":", 1)[0]
    return 10_000, sample_path(model, 10_000)


def sparse_design(df, factors, scale=True):
    """The one-hot design of `factors` (every one a categorical, its lowest
    level the reference) as a CSC matrix, its columns scaled to unit
    variance if `scale`; and the column names, C(x)[T.v]."""
    import scipy.sparse as sp
    n = df.height
    rows, cols, names = [], [], []
    p = 0
    for f in factors:
        v = df[f].to_numpy()
        levels = np.unique(v)[1:]
        if not len(levels):
            continue
        j = np.searchsorted(levels, v)
        hit = (j < len(levels)) & (levels[np.minimum(j, len(levels) - 1)] == v)
        rows.append(np.flatnonzero(hit))
        cols.append(p + j[hit])
        names += [f"C({f})[T.{x}]" for x in levels]
        p += len(levels)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    X = sp.csc_matrix((np.ones(len(r)), (r, c)), shape=(n, p))
    if scale:
        share = np.asarray(X.mean(axis=0)).ravel()
        sd = np.sqrt(share * (1 - share))
        sd[sd == 0] = 1.0
        X = X @ sp.diags(1.0 / sd)
        X = X.tocsc()
    return X, names


# --------------------------------------------------------------------------
# the child process
# --------------------------------------------------------------------------

def run_penalized(model, lib, path, workdir):
    import penalized_stream as ps
    fe = " | puma_id" if lib == "ps-fe" else ""
    opts = dict(workdir=str(workdir), verbose=False)
    t0 = time.perf_counter()
    extra = {}
    if model == "wage":
        fit = ps.lasso_stream(f"log_wage ~ {rhs(FACTORS[model])}{fe}", str(path),
                              penalty="cv", **opts)
        coefs = {}
        extra = {"selected": len(fit.selected()), "lambda_min": float(fit.lambda_min),
                 "cv_error": float(np.min(fit.cv_mean))}
    elif model == "gap":
        fit = ps.double_selection_stream(f"log_wage ~ female{fe}", str(path),
                                         controls=rhs(FACTORS[model]), vcov="hetero", **opts)
        coefs = {"female": float(fit.coef()["female"])}
        extra = {"selected": len(fit.double_selection.union),
                 "female_se": float(fit.se[fit.coefnames.index("female")])}
    elif model == "employment":
        # the streamed solver, or (ps-mem) the in-memory one, named rather than
        # left to solver="auto"
        fit = ps.lasso_logit_stream(f"employed ~ {rhs(FACTORS[model])}", str(path),
                                    penalty="cv",
                                    solver="in_memory" if lib == "ps-mem" else "streaming",
                                    **opts)
        coefs = {}
        extra = {"selected": len(fit.selected()), "lambda_min": float(fit.lambda_min),
                 "cv_error": float(np.min(fit.cv_mean))}
    else:
        fml = f"{OUTCOME[model]} ~ {rhs(FACTORS[model])}{fe}"
        # the streamed solver, or (ps-mem) the in-memory one, named rather than
        # left to solver="auto", which chooses by the machine's memory
        solver = "in_memory" if lib == "ps-mem" else "streaming"
        if model == "class":
            fit = ps.lasso_mlogit_stream(fml, str(path), levels=CLASS_LEVELS,
                                         grouped=lib == "ps-grouped", tol=TOL,
                                         solver=solver, **opts)
        else:
            fit = ps.lasso_ologit_stream(fml, str(path), tol=TOL, solver=solver, **opts)
        coefs = {}
        extra = {"selected": len(fit.selected()), "lambda_min": float(fit.lambda_min),
                 "cv_error": float(np.min(fit.cv_mean))}
    t_fit = time.perf_counter() - t0
    diag = getattr(fit, "diagnostics", {}) or {}
    return {"t_read": 0.0, "t_fit": t_fit, "n_obs": int(fit.n_obs),
            "iterations": int(diag.get("passes", 0) or 0), "converged": True,
            "k": len(fit.coefnames), "reported_disk_mb": float(diag.get("disk_peak_gb", 0) or 0)
            * 1000, "coefs": coefs, **extra}


def run_sklearn(model, path):
    import polars as pl
    t0 = time.perf_counter()
    y_name = OUTCOME[model]
    df = pl.read_parquet(path, columns=[y_name, *FACTORS[model]]).drop_nulls()
    X, names = sparse_design(df, FACTORS[model])
    y = df[y_name].to_numpy()
    del df
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    if model == "wage":
        from sklearn.linear_model import LassoCV
        m = LassoCV(cv=5, alphas=100, eps=1e-4, n_jobs=-1)
        m.fit(X, y)
        extra = {"selected": int(np.sum(m.coef_ != 0)), "lambda_min": float(m.alpha_),
                 "cv_error": float(np.min(m.mse_path_.mean(axis=1)))}
        its = int(np.max(m.n_iter_)) if np.ndim(m.n_iter_) else int(m.n_iter_)
    else:
        from sklearn.linear_model import LogisticRegressionCV
        # glmnet's grid: 100 penalties down to 1e-4 of the largest, as C = 1 / (n lambda);
        # the multinomial's largest over the levels, at the levels' shares
        n = X.shape[0]
        if model == "class":
            Y = (y[:, None] == np.array(CLASS_LEVELS)[None, :]).astype(float)
            g = np.abs(X.T @ (Y - Y.mean(axis=0)))
        else:
            g = np.abs(X.T @ (y - y.mean()))
        lam = float(np.max(g)) / n * np.geomspace(1.0, 1e-4, 100)
        m = LogisticRegressionCV(Cs=1.0 / (n * lam), l1_ratios=[1.0], solver="saga", cv=5,
                                 scoring="neg_log_loss", n_jobs=-1, max_iter=1000,
                                 use_legacy_attributes=False)
        m.fit(X, y)
        extra = {"selected": int(np.sum(m.coef_ != 0)),
                 "lambda_min": float(1.0 / (n * np.ravel(m.C_)[0]))}
        its = int(np.max(m.n_iter_))
    t_fit = time.perf_counter() - t0
    return {"t_read": t_read, "t_fit": t_fit, "n_obs": int(X.shape[0]), "iterations": its,
            "converged": True, "k": int(X.shape[1]) + 1, "coefs": {}, **extra}


def runner(config, n, path, workdir):
    model, lib = config.split(":", 1)
    if lib.startswith("ps"):
        return run_penalized(model, lib, path, workdir)
    if lib == "sk":
        return run_sklearn(model, path)
    raise ValueError(config)


# --------------------------------------------------------------------------
# the parent
# --------------------------------------------------------------------------

def r_command(model, path):
    def command(label, kind):
        lib = kind.split(":", 1)[1]
        if lib not in R_FITS:
            return None
        workdir = RESULTS_DIR / "work" / kind.replace(":", "_")
        family = {"employment": "binomial", "class": "multinomial",
                  "schooling": "cumulative"}.get(model, "gaussian")
        spec = dict(fit=R_FITS[lib], path=path, outcome=OUTCOME[model],
                    factors=FACTORS[model], nfolds=5, workdir=workdir, family=family,
                    grouped=lib.endswith("-grouped"), check=CHECK.get(model, []), tol=TOL)
        if model == "gap":
            spec["treatment"] = "female"
        cmd = external_command("R", **spec)
        return cmd or external_missing("R")
    return command


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="*", type=int)
    ap.add_argument("--model", choices=list(CONFIGS), action="append")
    ap.add_argument("--only", nargs="+", help="configuration labels to run")
    ap.add_argument("--timeout", type=float, help="seconds (default: TIMEOUT_S)")
    args = ap.parse_args(argv)
    sizes = args.sizes or DEFAULT_SIZES
    models = args.model or list(CONFIGS)
    out = RESULTS_DIR / "acs.csv"
    write_machine_info(RESULTS_DIR / "machine.json")
    for model in models:
        seen = set()
        for n in sizes:
            path = sample_path(model, n)
            n_model = min(n, TOTAL[POPULATION[model]])
            if n_model in seen:
                continue
            seen.add(n_model)
            configs = {label: f"{model}:{lib}" for label, lib in CONFIGS[model].items()
                       if lib not in OTHER_MODEL}
            configs.update({label: f"{model}:{lib}" for label, lib in CONFIGS[model].items()
                            if lib in OTHER_MODEL})
            run_configs(SCRIPT, out, model, n_model, path, configs,
                        command=r_command(model, path),
                        timeout=args.timeout or TIMEOUT_S[model],
                        only=args.only, reference=REFERENCE, warmup=warmup_data)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _, _, config, n, path, workdir = sys.argv
        run_child(runner, config, n, path, workdir)
    else:
        main()
