"""Views of one pass's cross-products: some of the variables, some of the
splits.

`CrossSubset` behaves as `hdfe_stream.core.crossprod.CrossProducts` does for
the fitting code (`_fit.fit`, `_rigorous.rigorous_penalty`): its splits are the
chosen ones, so a fit to it is a fit to those rows, cross-validated over those
splits. That is how double machine learning fits each fold's nuisances on the
other folds, with cross-validation inside them, and stability selection each
half-sample on its shards, without another pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ._folds import FOLD


class CrossSubset:
    """The cross-products of variables `idx` (positions in the parent's
    [outcome, covariates...] order) over splits `splits` (all by default)."""

    def __init__(self, cp, idx, splits=None):
        self._cp = cp
        self._idx = np.asarray(idx)
        S = cp.gram.shape[0]
        self._splits = np.arange(S) if splits is None else np.asarray(sorted(splits))
        ix = np.ix_(self._splits, self._idx, self._idx)
        self.gram = cp.gram[ix]
        self.sums = cp.sums[np.ix_(self._splits, self._idx)]
        self.weight_sums = cp.weight_sums[self._splits]
        self.counts = cp.counts[self._splits]
        self.n_obs = int(self.counts.sum())
        self.k_fe, self.n_levels = cp.k_fe, cp.n_levels
        self.weight_column, self.diagnostics = cp.weight_column, cp.diagnostics
        self.row_id = getattr(cp, "row_id", "row_id")

    @property
    def n_splits(self):
        return self.gram.shape[0]

    def total(self):
        return self.gram.sum(axis=0)

    def excluding(self, s):
        keep = [g for i, g in enumerate(self.gram) if i != s]
        return np.sum(keep, axis=0) if keep else np.zeros_like(self.gram[0])

    def rows(self) -> pl.LazyFrame:
        return self._apply(self._cp.rows())

    def _apply(self, rows: pl.LazyFrame) -> pl.LazyFrame:
        if len(self._splits) == self._cp.gram.shape[0]:
            return rows
        return rows.filter(pl.col(FOLD).is_in(self._splits.tolist()))


# bytes of saved rows per batch in `row_batches`
BATCH_BYTES = 256 * 2**20


def row_batches(cp, batch_bytes: int | None = None):
    """The saved rows of `cp` (a `CrossProducts`, or a view of one: anything
    whose `rows()` reads them), a bounded batch at a time, each a LazyFrame
    with the view's filters and columns applied.

    A streaming Polars query over the saved rows (`cp.rows()`) holds the
    whole file when it has thousands of columns, whatever its row groups;
    reading it in pyarrow batches keeps the memory to one batch.
    """
    views = []
    root = cp
    while hasattr(root, "_apply"):
        views.append(root)
        root = root._cp
    root.rows()                      # raises if the rows were not saved, or are gone
    # hdfe-stream's CrossProducts keeps its file as `_rows`; the logit double
    # selection's weighted rows (`_WeightedCross`) as `_path`, with columns
    path = getattr(root, "_rows", None) or root._path
    columns = getattr(root, "_names", None)
    pf = pq.ParquetFile(path)
    width = len(columns) if columns is not None else pf.metadata.num_columns
    size = max(1_000, (batch_bytes or BATCH_BYTES) // (8 * max(width, 1)))
    for batch in pf.iter_batches(batch_size=size, columns=columns):
        lf = pl.from_arrow(batch).lazy()
        for view in reversed(views):
            lf = view._apply(lf)
        yield lf


@dataclass
class SubDesign:
    """What the fitting code reads from a `Design`, for a `CrossSubset`."""

    depvar: str
    names: list
    unpenalized: list
    fe: list
    n_folds: int
    cp: Any
    shift: np.ndarray
    weights_type: str


def sub_design(design, target, controls, unpenalized=(), splits=None):
    """A `SubDesign` for the lasso of `target` on `controls` (names), over
    `splits`."""
    order = [design.depvar, *design.names]
    pos = {nm: i for i, nm in enumerate(order)}
    idx = [pos[target]] + [pos[c] for c in controls]
    cs = CrossSubset(design.cp, idx, splits)
    return SubDesign(depvar=target, names=list(controls),
                     unpenalized=[u for u in unpenalized if u in controls], fe=design.fe,
                     n_folds=cs.n_splits, cp=cs, shift=design.shift[idx],
                     weights_type=design.weights_type)
