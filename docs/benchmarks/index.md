# Benchmarks

```{note}
These benchmarks are being measured on EC2. The tables and figures below are
placeholders until the results are in.
```

The benchmarks fit three models to the American Community Survey's
2019-2023 Public Use Microdata Sample, the people aged 25 to 64 (7,994,026,
of whom 5,885,502 have a wage), in a random order, so that the first n rows
are a random sample of n. Every predictor is a set of indicators.

| Model | What is fitted | Compared with |
|---|---|---|
| Wage | a lasso of the log hourly wage on about 2,000 indicators (every predictor, the job's included), the penalty by 5-fold cross-validation over 100 penalties; and the same with the 2,462 PUMAs absorbed | scikit-learn's `LassoCV` on a sparse design; R's glmnet (`cv.glmnet`, sparse) and biglasso (`cv.biglasso`, file-backed) |
| Gender gap | post-double-selection for the effect of `female` on the log hourly wage, the same predictors as candidate controls, the plug-in penalty; and with the PUMAs absorbed | R's hdm (`rlassoEffect`) |
| Employment | a lasso logit of employment on 153 indicators, 5-fold cross-validation over 100 penalties | scikit-learn's `LogisticRegressionCV` (L1, saga, sparse); R's glmnet (`cv.glmnet`, binomial, sparse) |

Each configuration runs in its own process, from a Parquet file of the n
rows. The time includes reading the data and building the design (a library
that needs the data in memory reads the file first); the memory is the
process's peak resident memory. A configuration that runs out of memory or
exceeds an hour is not run at larger sizes. The scripts are in the
repository's `benchmarks/` folder.

## Machine

*Placeholder: the EC2 instance, its CPUs and memory, and the library
versions, from `benchmarks/results/machine.json`.*

## Lasso with cross-validation: the wage model

*Placeholder: the figure (`docs/figures/acs_wage.light.svg`) and the table
of time, peak memory and the number of predictors selected, by size and
library.*

## Post-double-selection: the gender gap

*Placeholder: the figure (`docs/figures/acs_gap.light.svg`) and the table of
time, peak memory, the estimate and its difference from hdm's, by size.*

## Lasso logit: employment

*Placeholder: the figure (`docs/figures/acs_employment.light.svg`) and the
table of time and peak memory by size and library.*

## What the results show

*Placeholder: where penalized-stream is faster or lighter, where the other
libraries win (small data; the penalized logit on data that fit in memory),
and the sizes at which each library ran out of memory or time.*

## Reproducing

```bash
pip install -e ".[benchmark]"
micromamba create -p benchmarks/external/.r -f benchmarks/external/environment.yml
python benchmarks/prepare_acs.py       # the ACS download (2.2 GB) and the sample
python benchmarks/acs_benchmark.py     # every model, every size
python benchmarks/plot_benchmarks.py   # the figures
```

`benchmarks/README.md` describes the harness, the options and the R setup.
