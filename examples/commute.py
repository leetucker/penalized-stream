"""Predicting commute time: a lasso Poisson regression of a worker's one-way
commute in minutes, cross-validated on the held-out Poisson deviance; rate
ratios; predicted minutes for new workers; and the model with PUMA fixed
effects.

    python examples/commute.py
"""

import math

import polars as pl
from acs_data import PREDICTORS, load_acs, rhs

from penalized_stream import lasso_poisson_stream

acs = load_acs()
# the workers who travel to work (commute_minutes is 0 for those who work from
# home or have no job)
commuters = pl.scan_parquet(acs).filter(pl.col("commute_minutes") > 0)
# the person's characteristics, as in the employment example, and three of the
# job's: the class of worker, usual hours, and how they get there (not the
# occupation or industry, 800 indicators between them, to keep the example
# quick)
factors = [p for p in PREDICTORS
           if p not in ("birthplace", "language", "ancestry", "degree_field")]
factors += ["worker_class", "hours", "commute_mode"]
fml = f"commute_minutes ~ {rhs(factors)}"
train = commuters.filter(pl.int_range(pl.len()) % 5 != 0)
test = commuters.filter(pl.int_range(pl.len()) % 5 == 0)

# ---- 5-fold cross-validation on the held-out deviance, 30 penalties
fit = lasso_poisson_stream(fml, train, n_lambdas=30, verbose=False)
print(f"{fit.n_obs:,} commuters, {len(fit.coefnames)} indicators; "
      f"{len(fit.selected())} selected at lambda_min, "
      f"{len(fit.selected('lambda_1se'))} at lambda_1se")
print(f"solver: {fit.diagnostics['solver']}")

# the coefficients are log rate ratios: exp() is the ratio of expected minutes
# to the reference level's, here a car, truck or van (commute_mode 1)
coef = fit.coef()
modes = {2: "bus", 3: "subway or elevated rail", 4: "commuter rail", 9: "bicycle",
         10: "walked"}
print(pl.DataFrame({"mode": list(modes.values()),
                    "rate ratio": [math.exp(coef.get(f"C(commute_mode)[T.{m}]", 0.0))
                                   for m in modes]}))

# ---- predicted minutes for the held-out 20%, lazily: xb is the log of the mean
pred = fit.predict(test).with_columns(mu=pl.col("xb").exp())
y, mu = pl.col("commute_minutes"), pl.col("mu")
deviance = 2 * (y * (y / mu).log() - (y - mu))
summary = pred.select(predicted=mu.mean(), observed=y.mean(),
                      mean_abs_error=(y - mu).abs().mean(),
                      deviance=deviance.mean()).collect()
print(summary)

# by decile of the prediction: the means agree if the model is calibrated
deciles = (pred.with_columns(decile=(mu.rank() * 10 / pl.len()).ceil())
               .group_by("decile").agg(predicted=mu.mean(), observed=y.mean())
               .sort("decile").collect())
print(deciles)

# ---- one fixed effect: the PUMA where the worker lives (never penalized),
# cross-validated on the same folds
fe = lasso_poisson_stream(f"{fml} | puma_id", train, n_lambdas=30, verbose=False)
held = (fe.predict(test).with_columns(mu=pl.col("xb").exp())
          .select(deviance=deviance.mean()).collect().item())
print(f"with PUMA fixed effects: {len(fe.selected())} selected; "
      f"held-out deviance {held:.3f} (without: {summary['deviance'].item():.3f})")
