"""A first look: a cross-validated lasso of wages, and the gender wage gap by
post-double-selection, on the American Community Survey.

    python examples/quickstart.py

The data are California's people aged 25 to 64 in the 2023 ACS (a 70 MB
download from the Census Bureau the first time; see acs_data.py).
"""

from pathlib import Path

import polars as pl
from acs_data import EDUCATION, WAGE_PREDICTORS, load_acs, rhs

from penalized_stream import double_selection_stream, lasso_stream

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
acs = load_acs()                       # a Parquet file; never read whole

# ---- prediction: the log hourly wage from about 2,000 indicators (age,
# education, occupation, industry, hours, birthplace, ...), the penalty by
# 5-fold cross-validation
fit = lasso_stream(f"log_wage ~ {rhs(WAGE_PREDICTORS)}", acs, verbose=False)
print(f"{fit.n_obs:,} workers, {len(fit.coefnames)} indicators, "
      f"{len(fit.selected())} selected at lambda_min, "
      f"{len(fit.selected('lambda_1se'))} at lambda_1se")
print(f"cross-validated mean squared error: {fit.cv_mean.min():.4f} "
      f"(with no predictors: {fit.cv_mean.max():.4f})")

# education's coefficients, in log points relative to no schooling, holding
# the other selected indicators fixed (shrunk toward zero by the penalty)
coef = fit.coef()
print(pl.DataFrame({"education": list(EDUCATION.values()),
                    "coefficient": [coef.get(f"C(education)[T.{k}]", 0.0) for k in EDUCATION]}))

ax = fit.plot_cv()
ax.figure.savefig(OUT / "quickstart_cv.svg")

# ---- inference: the gap between women's and men's wages, controlling for
# whichever of the same indicators two lassos select (one of the wage, one
# of being female), with robust standard errors
controls = rhs([p for p in WAGE_PREDICTORS if p != "female"])
gap = double_selection_stream("log_wage ~ female", acs, controls=controls, verbose=False)
b, se = gap.coef()["female"], gap.se[gap.coefnames.index("female")]
print(f"gender gap: {b:.4f} log points (se {se:.4f}), "
      f"with {len(gap.double_selection.union)} controls selected")
print(gap.double_selection.summary_text())
