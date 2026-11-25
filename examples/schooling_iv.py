"""The return to schooling with instruments: years of schooling instrumented
by quarter of birth and its interactions with the state of birth, for the
US-born (Angrist and Krueger 1991, with many instruments as in Belloni, Chen,
Chernozhukov and Hansen 2012), the controls (and the instruments) selected
by lassos.

    python examples/schooling_iv.py

Compulsory-schooling laws bind by age, so where a child's birthday falls in
the school year changes how much schooling they get before they may leave.
With some 200 quarter-by-state instruments, most are weak at best:
`select_instruments=True` keeps only those that predict schooling beyond
chance, and here, in recent cohorts, it keeps none. The first-stage F of the
quarter of birth alone says why: with instruments this weak, 2SLS is
unreliable, and an estimate from it should not be reported. The sup-score
test, whose confidence set stays valid however weak the instruments are,
says how little the instruments tell us.
"""

import polars as pl
from acs_data import PREDICTORS, load_acs, rhs
from hdfe_stream import feols_stream

from penalized_stream import double_selection_iv_stream, double_selection_stream

# the US-born, whose schooling the states' compulsory-schooling laws set:
# their birthplace is a state (POBP 1-56)
acs = pl.scan_parquet(load_acs()).filter(pl.col("birthplace") <= 56)
# the controls: everything but schooling itself (education, field of degree)
# and the instruments' quarter of birth; the job's characteristics are left
# out too (PREDICTORS), since schooling changes them
controls = rhs([p for p in PREDICTORS if p not in ("education", "degree_field")])
instruments = "C(birth_quarter) + C(birth_quarter):C(birthplace)"   # x state of birth


def show(label, fit):
    b, se = fit.coef()["schooling"], fit.se[fit.coefnames.index("schooling")]
    print(f"{label:58s} {b:7.4f}  (se {se:.4f})")


# ---- OLS for comparison, with the same candidate controls selected by
# post-double-selection (not the job's characteristics, which schooling
# itself changes)
ols = double_selection_stream("log_wage ~ schooling", acs, controls=controls, verbose=False)
show("OLS, post-double-selection", ols)

# ---- the instruments selected by a lasso of schooling on them and the
# controls (hdm's rlassoIV): with the plug-in penalty, an instrument enters
# only if it predicts schooling beyond chance, given the controls
try:
    iv = double_selection_iv_stream(f"log_wage ~ 1 + [schooling ~ {instruments}]", acs,
                                    controls=controls, select_instruments=True,
                                    verbose=False)
    show("2SLS on the union (select_instruments=True)", iv)
except ValueError as exc:
    print(f"select_instruments=True: {exc}")

# ---- the three quarter-of-birth indicators alone, every one used: the
# controls selected for the wage, schooling and each instrument
few = double_selection_iv_stream("log_wage ~ 1 + [schooling ~ C(birth_quarter)]", acs,
                                 controls=controls, sup_score=True, verbose=False)
show("2SLS, quarter of birth (union of selected controls)", few)
po = double_selection_iv_stream("log_wage ~ 1 + [schooling ~ C(birth_quarter)]", acs,
                                controls=controls, method="partialling_out", verbose=False)
show("2SLS, quarter of birth (partialling out, hdm's)", po)
print(f"  first-stage F: {few.f_stat_1st_stage[0]:.2f}")

# OLS on schooling alone, with no controls
show("OLS, no controls", feols_stream("log_wage ~ schooling", acs, vcov="hetero",
                                      verbose=False))

# ---- the sup-score test (one more pass): does any instrument's correlation
# with the wage, net of schooling times the effect, exceed chance? Its
# confidence set is every effect it does not reject
test = few.double_selection.sup_score
print(test.summary_text())
print(test.grid[[0, 25, 50, 75, 100]])
