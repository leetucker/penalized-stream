# Benchmarks

```bash
pip install -e ".[benchmark]"          # scikit-learn, matplotlib

python benchmarks/prepare_acs.py        # downloads the ACS 2019-2023 PUMS (2.2 GB), builds the sample
python benchmarks/acs_benchmark.py      # every model: 10,000 rows to the whole ACS
python benchmarks/acs_benchmark.py --model wage 10000 100000
python benchmarks/plot_benchmarks.py    # docs/figures/acs_*.svg from results/acs.csv
```

| model | what is fitted | compared with |
|---|---|---|
| `wage` | a lasso of the log hourly wage on about 2,000 indicators (every predictor, the job's included), the penalty by 5-fold cross-validation over 100 penalties; and the same with the 2,462 PUMAs absorbed | scikit-learn's `LassoCV` (sparse design); R: glmnet's `cv.glmnet` (sparse), biglasso's `cv.biglasso` (file-backed) |
| `gap` | post-double-selection for the gender wage gap, the same predictors as candidate controls, the plug-in penalty; and with the PUMAs absorbed | R: hdm's `rlassoEffect` |
| `employment` | a lasso logit of employment on 153 indicators (the predictors that do not describe a job, without the four widest), 5-fold cross-validation over 100 penalties | scikit-learn's `LogisticRegressionCV` (L1, saga, sparse); R: glmnet's `cv.glmnet` (binomial, sparse) |
| `class` | a lasso multinomial logit of the class of worker in four groups (private for-profit, private nonprofit, government, self-employed) of the 5,871,734 workers with a wage, on 16 predictors of a person, 5-fold cross-validation over 100 penalties, by the streamed and the in-memory solver; with the grouped penalty; and with the PUMAs absorbed | scikit-learn's `LogisticRegressionCV` (L1, saga, multinomial, sparse); R: glmnet's `cv.glmnet` (multinomial, ungrouped and grouped, sparse) |
| `schooling` | a lasso ordered logit of educational attainment in five levels on 18 predictors of a person that do not describe schooling, 5-fold cross-validation over 100 penalties; and with the PUMAs absorbed | R: ordinalNet's `ordinalNetTune` (the parallel cumulative logit, dense design) |

The data are the people aged 25 to 64 in the American Community Survey's
2019-2023 Public Use Microdata Sample (7,994,026 people, 5,885,502 of them
with a wage), built by `examples/acs_data.py` (which the examples use too)
and shuffled, so that the first n rows are a random sample of n. The
specifications, and the reasons for them, are at the top of
`acs_benchmark.py`.

Each configuration runs in its own subprocess (`_harness.py`), which reports
wall time (reading the data plus fitting), peak resident memory (`VmHWM`) and
the peak size of its work directory. Before its first penalized-stream
configuration of each kind, every process fits that configuration once on
10,000 rows, untimed: numba compiles the kernels on first use and caches them
on disk, a one-time cost that would otherwise be charged to whichever
configuration ran first. Results are upserted into `results/acs.csv` as they
come, so a run can be interrupted and resumed for some sizes
(`acs_benchmark.py 3000000 --model wage --only "glmnet (R, sparse)"`);
`results/machine.json` records the machine and library versions. A
configuration that fails, runs out of memory or exceeds `--timeout` (an hour;
six for the employment, class and schooling models) is not run at larger sizes, including in a
later process: the CSV says it failed. `PENALIZED_BENCH_RESULTS` (and, for
the figures, `PENALIZED_BENCH_FIGURES`) send a trial run elsewhere, leaving
the published numbers alone.

**Tolerances.** penalized-stream's multinomial and ordered fits use
`tol = 1e-7` (`TOL` in `acs_benchmark.py`). glmnet's multinomial fits use the
same value for `thresh`, which is the same test (the largest change in a
coefficient, squared and weighted by its curvature), and fit every penalty
(`fdev = 0`: glmnet otherwise ends the path early once the deviance stops
improving). ordinalNet's tolerances test something different (the relative
change in the objective) and keep their defaults, with every penalty fitted
(`stopThresh = 0`). The same tolerance does not give the same accuracy,
since each solver stops when its own test is met, so `accuracy.py` measures
what each library reaches: it fits the path on all the rows at the same 100
penalties with these settings and reports the deviance's largest and median
relative difference from penalized-stream's streamed solver at
`tol = 1e-12`, in `results/accuracy.csv`:

    python benchmarks/accuracy.py                    # 100,000 rows, class and schooling

**What is compared.** The cross-validated fits use different folds in each
library, so their coefficients are not compared; the CSV records each one's
number of selected predictors, its chosen penalty (on its own scale) and its
cross-validated error. The post-double-selection estimates are compared
(`max_abs_diff`, against penalized-stream's at the same size): with the same
plug-in penalty, penalized-stream and hdm select the same controls.

## R

The R packages run from `external/penalized.R`, given what to fit as JSON,
and report their own time and memory as the Python children do. R is not a
dependency: where it is not installed, its configurations print "skipped"
and write nothing. Install it where `_harness.py` looks:

```bash
# R and its packages, from conda-forge, at the versions measured
micromamba create -p benchmarks/external/.r -f benchmarks/external/environment.yml
```

or point `PENALIZED_BENCH_RSCRIPT` at an `Rscript`. glmnet and hdm use one
thread (they have no option for more); biglasso is given every logical CPU.

## On EC2

`ec2/` (not in the public repository: its settings name the AWS account's
bucket) runs these benchmarks on a spot instance, a c8id.4xlarge, as
hdfe-stream's are run, with the results written to S3 as they come and a
resume after an interruption.
