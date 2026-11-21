"""One lasso (or elastic net) of a target on controls, from a `SubDesign`,
at a penalty chosen the way the estimators choose it: cross-validation over
the subset's splits, an information criterion, the plug-in penalty, or a value.
The coefficients and intercept returned are for the stored (shifted, or with
fixed effects residualized) values, which is what the cross-products hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _fit, _groups


@dataclass
class Nuisance:
    beta: np.ndarray        # (k,) on the controls' own scale
    intercept: float        # for the stored values
    penalty: float
    selected: list


def fit_nuisance(sub, *, penalty, l1_ratio=1.0, standardize=True, tol=1e-7, groups=None,
                 cluster=None, rigorous_options=None, n_lambdas=100) -> Nuisance:
    ids = None
    if groups is not None:
        ids = _groups.assign(sub.names, groups, sub.unpenalized)[1]
    if penalty == "rigorous":
        from ._rigorous import rigorous_penalty
        lam, loadings, _ = rigorous_penalty(sub, cluster=cluster, standardize=standardize,
                                            tol=tol, **(rigorous_options or {}))
        path = _fit.fit(sub, l1_ratio=1.0, penalty=lam, n_lambdas=n_lambdas,
                        lambda_min_ratio=None, standardize=standardize, tol=tol,
                        loadings=loadings, cv=False)
        i = len(path.lambdas) - 1
    else:
        needs_cv = penalty in _fit.CV_RULES
        path = _fit.fit(sub, l1_ratio=l1_ratio, penalty=penalty, n_lambdas=n_lambdas,
                        lambda_min_ratio=None, standardize=standardize, tol=tol,
                        cv=needs_cv, groups=ids)
        i, _ = _fit.choose(path, penalty)
    m = _fit.full_moments(sub.cp, standardize)
    beta = path.coef[i]
    return Nuisance(beta=beta, intercept=float(m.mean[0] - beta @ m.mean[1:]),
                    penalty=float(path.lambdas[i]),
                    selected=[c for c, b in zip(sub.names, beta, strict=True) if b != 0.0])
