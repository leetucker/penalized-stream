# penalized-stream

Lasso, ridge and elastic net for data that do not fit in memory, with any
number of absorbed fixed effects, cross-validated from one pass over the
data, and inference after selection: post-double-selection (with
instruments, too), double machine learning, the debiased lasso and stability
selection; and the penalized logit, with post-double-selection for a binary
outcome. Results are tested against R's glmnet, grpreg, hdm, hdi, stabs and
DoubleML, and scikit-learn.

```python
from penalized_stream import double_selection_stream, lasso_stream

fit = lasso_stream(
    "log_wage ~ C(age) + C(education) + C(occupation) + C(industry) | puma_id",
    "acs/*.parquet",              # a Parquet path or glob, never fully loaded
    workdir="scratch",            # where intermediates go: disk, not memory
)
fit.summary()                     # the selected predictors at lambda_min
fit.plot_cv()

gap = double_selection_stream(
    "log_wage ~ female | puma_id",
    "acs/*.parquet",
    controls="C(age) + C(education) + C(occupation) + C(industry) + C(hours)",
    vcov={"CRV1": "puma_id"},
)
gap.summary()                     # the gap, with clustered standard errors
```

Formulas follow [pyfixest](https://github.com/py-econometrics/pyfixest)
syntax and are compiled by
[hdfe-stream](https://leetucker.github.io/hdfe-stream/), so coefficient names
and coding match pyfixest's. The fixed effects after `|` are partialled out as
hdfe-stream's regressions partial them out, and are never penalized.

## When to use this, and when not to

To choose a method, see [Choosing a method](choosing.md).

Use penalized-stream when the data are large (millions of rows, or more than
fits in memory), or when there are fixed effects with many levels, and the
number of predictors is in the tens to thousands:

- a lasso, ridge, elastic net or group lasso, with the penalty chosen by
  cross-validation, an information criterion or the plug-in rule;
- cross-validation with folds of rows or of groups, which costs no more
  reading than one fit;
- the effect of a treatment with many candidate controls
  (post-double-selection, double machine learning), with robust or clustered
  standard errors;
- confidence intervals for many coefficients at once (the debiased lasso),
  or a reliable list of selected predictors (stability selection).

Use something else when:

- **There are more predictors than rows**, or more than about 20,000
  predictors: the cross-products grow with the square of the width, and a
  solver that works on the rows (glmnet, scikit-learn, skglm) is the right
  tool.
- **You need a penalized logit with several fixed effects, a penalized
  probit or a penalized Poisson regression**: not yet available; use glmnet,
  glum or scikit-learn.
- **You need inference that stays valid with weak instruments** (the
  sup-score test): not available; `double_selection_iv_stream` reports the
  first-stage F.
- **You fit a penalized logit to data that fit in memory, and speed matters
  most**: it reads the data a few times per penalty, where glmnet works on
  the rows in memory.
- **You want machine learning beyond linear models** (forests, boosting,
  neural nets).

```{note}
Benchmarks on the American Community Survey, from 10,000 rows to the
5.9 million workers of the 2019-2023 file, against scikit-learn, glmnet,
biglasso and hdm, are being measured; see [Benchmarks](benchmarks/index.md).
```

## How it is fast

- **One pass, then small matrices.** A squared-error loss needs the data only
  through its cross-products. One pass over the rows (with the fixed effects
  partialled out) accumulates them, and the whole penalty path is solved from
  them, without touching the rows again.
- **Cross-validation in the same pass.** The pass keeps each fold's
  cross-products apart, so each fold's training fit and held-out error come
  from the same small matrices: a path of 100 penalties over 5 folds takes
  well under a second, whatever the number of rows.
- **Fixed effects without dummies.** The fixed effects are partialled out by
  hdfe-stream, as its regressions do, so a fixed effect with millions of
  levels costs no more columns.

See [How it works](how_it_works.md).

```{toctree}
:hidden:
:maxdepth: 2

choosing
examples/index
how_it_works
conventions
fixed_effects_cv
resources
benchmarks/index
reference/index
changelog
```
