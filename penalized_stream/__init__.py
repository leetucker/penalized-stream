"""Penalized regression on data larger than memory.

Lasso, ridge and elastic net with absorbed fixed effects, cross-validated
from one pass over the data, and post-double-selection inference.
"""

# ruff: noqa: E402  (the limits come before every import that loads polars)

# first, before polars is imported: cap the threads and Polars' memory at a
# scheduler's or a cgroup's allocation (a no-op where none is found), which
# Polars reads only at import. See stream_limits.
import stream_limits as _stream_limits

_stream_limits.apply_scheduler_defaults()

from ._sup_score import SupScoreTest
from .api import elastic_net_stream, lasso_stream, ridge_stream
from .categorical import (
    PenalizedCategoricalResult,
    elastic_net_mlogit_stream,
    elastic_net_ologit_stream,
    elastic_net_oprobit_stream,
    lasso_mlogit_stream,
    lasso_ologit_stream,
    lasso_oprobit_stream,
)
from .debiased import DebiasedLassoResult, debiased_lasso_stream
from .double_ml import DoubleMLResult, double_ml_stream
from .double_selection import DoubleSelection, double_selection_stream
from .double_selection_iv import DoubleSelectionIV, double_selection_iv_stream
from .double_selection_logit import double_selection_logit_stream
from .logit import (
    PenalizedLogitResult,
    elastic_net_logit_stream,
    elastic_net_poisson_stream,
    elastic_net_probit_stream,
    lasso_logit_stream,
    lasso_poisson_stream,
    lasso_probit_stream,
)
from .reporting import etable
from .results import PenalizedResult
from .stability import StabilityResult, stability_selection_stream

__version__ = "0.1.0.dev0"

__all__ = [
    "DebiasedLassoResult",
    "DoubleMLResult",
    "DoubleSelection",
    "DoubleSelectionIV",
    "PenalizedCategoricalResult",
    "PenalizedLogitResult",
    "PenalizedResult",
    "StabilityResult",
    "SupScoreTest",
    "debiased_lasso_stream",
    "double_ml_stream",
    "double_selection_iv_stream",
    "double_selection_logit_stream",
    "double_selection_stream",
    "elastic_net_logit_stream",
    "elastic_net_mlogit_stream",
    "elastic_net_ologit_stream",
    "elastic_net_oprobit_stream",
    "elastic_net_poisson_stream",
    "elastic_net_probit_stream",
    "elastic_net_stream",
    "etable",
    "lasso_logit_stream",
    "lasso_mlogit_stream",
    "lasso_ologit_stream",
    "lasso_oprobit_stream",
    "lasso_poisson_stream",
    "lasso_probit_stream",
    "lasso_stream",
    "ridge_stream",
    "stability_selection_stream",
]
