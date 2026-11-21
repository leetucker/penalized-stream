"""Penalized regression on data larger than memory.

Lasso, ridge and elastic net with absorbed fixed effects, cross-validated
from one pass over the data, and post-double-selection inference.
"""

from .api import elastic_net_stream, lasso_stream, ridge_stream
from .debiased import DebiasedLassoResult, debiased_lasso_stream
from .double_ml import DoubleMLResult, double_ml_stream
from .double_selection import DoubleSelection, double_selection_stream
from .reporting import etable
from .results import PenalizedResult
from .stability import StabilityResult, stability_selection_stream

__version__ = "0.1.0.dev0"

__all__ = [
    "DebiasedLassoResult",
    "DoubleMLResult",
    "DoubleSelection",
    "PenalizedResult",
    "StabilityResult",
    "debiased_lasso_stream",
    "double_ml_stream",
    "double_selection_stream",
    "elastic_net_stream",
    "etable",
    "lasso_stream",
    "ridge_stream",
    "stability_selection_stream",
]
