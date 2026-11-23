"""Which factors predict wages reliably: stability selection over 100
half-samples, each factor a group (in or out whole), with the bound on the
expected number of false selections.

    python examples/stability.py
"""

from acs_data import WAGE_PREDICTORS, load_acs, rhs

from penalized_stream import stability_selection_stream

acs = load_acs()

# each factor's indicators as one group; a factor is stable if it is
# selected in at least 75% of the half-samples, with at most one false
# selection expected (Shah and Samworth's bound)
stab = stability_selection_stream(f"log_wage ~ {rhs(WAGE_PREDICTORS)}", acs,
                                  groups="factors", cutoff=0.75, pfer=1.0, verbose=False)
print(stab.summary_text())
print(stab.tidy().head(12))
