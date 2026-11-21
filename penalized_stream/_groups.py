"""Groups of coefficients that a group lasso keeps or drops together.

``groups="factors"``: the indicators of each factor of the formula (``C(x)``,
``i(x)``, a string column, an interaction of factors) are one group; every
other covariate is a group of its own. A dict names groups explicitly:
``{"region": ["C(region)[T.b]", "C(region)[T.c]"], ...}``; covariates it does
not name are groups of their own. Unpenalized covariates are never in a
penalized group.
"""

from __future__ import annotations

import re

import numpy as np

_LEVEL = re.compile(r"\[[^\[\]]*\]")       # C(x)[T.b], x[b]
_I_TERM = re.compile(r"^([^:]+)::[^:]+(?::(.+))?$")   # i(x): x::3; i(x, z): x::3:z
_I_LEVEL = re.compile(r"::[^:]+")


def factor_key(name: str) -> str:
    """The factor a coefficient's name belongs to (its own name if none):
    ``C(x)[T.b]`` -> ``C(x)``, ``x::3`` -> ``i(x)``, ``x::3:z`` -> ``i(x, z)``."""
    m = _I_TERM.match(name)
    if m:
        return f"i({m.group(1)})" if m.group(2) is None else f"i({m.group(1)}, {m.group(2)})"
    key = _LEVEL.sub("", name)
    return _I_LEVEL.sub("", key)


def assign(names, groups, unpenalized):
    """(labels, ids): each covariate's group label, and integer ids in order
    of first appearance (unpenalized covariates are groups of their own)."""
    if groups is None:
        labels = list(names)
    elif groups == "factors":
        labels = [nm if nm in unpenalized else factor_key(nm) for nm in names]
    elif isinstance(groups, dict):
        where = {}
        for label, members in groups.items():
            members = [members] if isinstance(members, str) else list(members)
            for nm in members:
                if nm not in names:
                    raise ValueError(f"groups: {nm!r} (in {label!r}) is not a covariate")
                if nm in where:
                    raise ValueError(f"groups: {nm!r} is in two groups")
                if nm in unpenalized:
                    raise ValueError(f"groups: {nm!r} is unpenalized, so it cannot be in "
                                     "a penalized group")
                where[nm] = str(label)
        labels = [where.get(nm, nm) for nm in names]
    else:
        raise ValueError("groups must be None, 'factors' or a dict of group -> names")
    order = {lab: i for i, lab in enumerate(dict.fromkeys(labels))}
    return labels, np.array([order[lab] for lab in labels], dtype=np.int64)
