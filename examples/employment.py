"""Predicting employment: a lasso logit of whether someone aged 25 to 64 is
employed, from characteristics that do not describe a job, cross-validated
on the held-out deviance; probabilities for new people; and the logit with
state fixed effects.

    python examples/employment.py
"""

import polars as pl
from acs_data import PREDICTORS, load_acs, rhs

from penalized_stream import lasso_logit_stream

acs = load_acs()
# not the job's characteristics (they say whether someone works), and not the
# four widest factors (birthplace, language, ancestry, field of degree), to
# keep the example quick: 28 factors, about 150 indicators
factors = [p for p in PREDICTORS
           if p not in ("birthplace", "language", "ancestry", "degree_field")]
fml = f"employed ~ {rhs(factors)}"
train = pl.scan_parquet(acs).filter(pl.int_range(pl.len()) % 5 != 0)
test = pl.scan_parquet(acs).filter(pl.int_range(pl.len()) % 5 == 0)

# ---- 5-fold cross-validation on the held-out deviance, 30 penalties (the
# logit reads the data a few times per penalty, so fewer than the default
# 100 keeps the example fast)
fit = lasso_logit_stream(fml, train, n_lambdas=30, verbose=False)
print(f"{fit.n_obs:,} people, {len(fit.coefnames)} indicators; "
      f"{len(fit.selected())} selected at lambda_min, "
      f"{len(fit.selected('lambda_1se'))} at lambda_1se")
print(f"passes over the data: {fit.diagnostics['passes']}")

# which characteristics matter most: the disability items and coverage types
coef = fit.coef()
keys = [k for k in coef if k.startswith(("C(cognitive)", "C(ambulatory)",
                                         "C(insurance_medicaid)", "C(enrolled)"))]
print(pl.DataFrame({"term": keys, "log odds": [coef[k] for k in keys]}))

# ---- probabilities for the held-out 20%, lazily: xb is the log odds
pred = fit.predict(test).with_columns(p=1 / (1 + (-pl.col("xb")).exp()))
summary = pred.select(
    mean_p=pl.col("p").mean(), employed=pl.col("employed").mean(),
    brier=((pl.col("p") - pl.col("employed")) ** 2).mean()).collect()
print(summary)

# by decile of the predicted probability: calibrated if the two columns agree
deciles = (pred.with_columns(decile=(pl.col("p").rank() * 10 / pl.len()).ceil())
               .group_by("decile").agg(predicted=pl.col("p").mean(),
                                       observed=pl.col("employed").mean())
               .sort("decile").collect())
print(deciles)

# ---- one fixed effect: state (never penalized), chosen by the BIC
fe = lasso_logit_stream(f"{fml} | state", train, penalty="bic", verbose=False)
print(f"with state fixed effects (BIC): {len(fe.selected())} selected")
