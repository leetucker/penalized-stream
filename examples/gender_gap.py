"""The gender wage gap after selecting controls: post-double-selection, with
robust and clustered standard errors; double machine
learning; the debiased lasso; and why it takes two lassos.

    python examples/gender_gap.py
"""

import polars as pl
from acs_data import WAGE_PREDICTORS, load_acs, rhs
from hdfe_stream import feols_stream

from penalized_stream import debiased_lasso_stream, double_ml_stream, double_selection_stream

acs = load_acs()
controls = rhs([p for p in WAGE_PREDICTORS if p != "female"])


def show(label, fit, name="female"):
    b, se = fit.coef()[name], fit.se[fit.coefnames.index(name)]
    print(f"{label:52s} {b:8.4f}  (se {se:.4f})")


# ---- no controls: the raw gap
show("no controls", feols_stream("log_wage ~ female", acs, vcov="hetero", verbose=False))

# ---- post-double-selection: a lasso of the wage and a lasso of being female
# on the ~2,000 candidate controls, the plug-in penalty, then OLS on the union
pds = double_selection_stream("log_wage ~ female", acs, controls=controls, verbose=False)
show("post-double-selection", pds)
print(pds.double_selection.summary_text().splitlines()[0])

# clustered by PUMA (areas of about 100,000 people): the plug-in penalty's
# loadings are clustered too, so the selected controls can change, and the
# interval widens if people in an area share shocks
cl = double_selection_stream("log_wage ~ female", acs, controls=controls,
                             vcov={"CRV1": "puma_id"}, verbose=False)
show("post-double-selection, clustered by PUMA", cl)

# ---- double machine learning: cross-fitted lasso nuisances, 5 folds,
# repeated 3 times
dml = double_ml_stream("log_wage ~ female", acs, controls=controls, n_repeats=3,
                       verbose=False)
show("double machine learning (3 repeats)", dml)

# ---- the debiased lasso: one model, an interval for the coefficient on
# female (and any others you name)
deb = debiased_lasso_stream(f"log_wage ~ female + {controls}", acs,
                            coefficients=["female"], vcov="hetero", verbose=False)
show("debiased lasso", deb)

# ---- why two lassos: the wage's lasso alone keeps the controls that predict
# wages; the second keeps those that predict being female, which bias the
# gap if left out even when they predict wages only weakly
ds = pds.double_selection
only_female = [c for c in ds.selected["female"] if c not in ds.selected["log_wage"]]
print(pl.DataFrame({"selected for": list(ds.selected),
                    "controls": [len(v) for v in ds.selected.values()]}))
print(f"{len(only_female)} controls are in the union only through the lasso of female, "
      f"for example {', '.join(only_female[:4])}")
