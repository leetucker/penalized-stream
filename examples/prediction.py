"""Predicting wages: the lasso, ridge and elastic net on the same folds, the
penalty by cross-validation or a criterion, factors selected whole (the
group lasso), PUMA fixed effects, and predictions for new people.

    python examples/prediction.py
"""

import polars as pl
from acs_data import WAGE_PREDICTORS, load_acs, rhs

from penalized_stream import elastic_net_stream, etable, lasso_stream, ridge_stream

acs = load_acs()
train = pl.scan_parquet(acs).filter(pl.int_range(pl.len()) % 5 != 0)    # 80% to fit
test = pl.scan_parquet(acs).filter(pl.int_range(pl.len()) % 5 == 0)     # 20% held out
fml = f"log_wage ~ {rhs(WAGE_PREDICTORS)}"

# ---- three penalties on the same folds (seed=0 by default), compared by
# their cross-validated error at lambda_min
fits = {"lasso": lasso_stream(fml, train, verbose=False),
        "elastic net (0.5)": elastic_net_stream(fml, train, l1_ratio=0.5, verbose=False),
        "ridge": ridge_stream(fml, train, verbose=False)}
print(pl.DataFrame({"method": list(fits),
                    "cv error": [f.cv_mean.min() for f in fits.values()],
                    "selected": [len(f.selected()) for f in fits.values()]}))

# ---- the held-out error of each, from lazy predictions (xb) on the 20%
# with a wage
def held_out(fit, which=None):
    pred = fit.predict(test.filter(pl.col("log_wage").is_not_null()), which=which)
    return pred.select(((pl.col("xb") - pl.col("log_wage")) ** 2).mean()).collect().item()


for name, f in fits.items():
    print(f"{name:18s} held-out mean squared error {held_out(f):.4f}")

# ---- the penalty: lambda_1se keeps fewer predictors at little cost in
# error; the BIC chooses without folds
lasso = fits["lasso"]
bic = lasso_stream(fml, train, penalty="bic", verbose=False)
print(f"lambda_min: {len(lasso.selected())} selected, held-out {held_out(lasso):.4f}")
print(f"lambda_1se: {len(lasso.selected('lambda_1se'))} selected, "
      f"held-out {held_out(lasso, 'lambda_1se'):.4f}")
print(f"BIC:        {len(bic.selected())} selected, held-out {held_out(bic):.4f}")

# ---- the group lasso: each factor in or out whole, so the question is
# which factors predict wages, not which levels
grouped = lasso_stream(fml, train, groups="factors", penalty="cv_1se", verbose=False)
factors = sorted({t.split(")")[0] + ")" for t in grouped.selected()})
dropped = sorted(set(rhs(WAGE_PREDICTORS).split(" + ")) - set(factors))
print(f"group lasso at lambda_1se: {len(factors)} of {len(WAGE_PREDICTORS)} factors kept; "
      f"dropped: {', '.join(dropped)}")

# ---- PUMA fixed effects (2,462 areas, never penalized), with folds of
# PUMAs, so the held-out error is that of new areas' people
fe = lasso_stream(f"{fml} | puma_id", train, fold_by="puma_id", verbose=False)
print(f"with PUMA fixed effects: cv error {fe.cv_mean.min():.4f}, "
      f"{len(fe.selected())} selected")

# the two fits side by side; keep= takes regular expressions, as pyfixest's
print(etable([lasso, bic], type="md", keep=[r"C\(education\)\[T\.(16|21|22|24)\]"],
             model_heads=["lambda_min", "BIC"]))
