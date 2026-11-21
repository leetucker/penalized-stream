"""One pass over the residualized rows that `cross_products` saved, to form
an estimator's scores and their variance: Sum_i s_i s_i' without clusters,
or Sum_g (Sum_{i in g} s_i)(...)' with them.

The rows are grouped by the streamed fixed effect, not by an arbitrary
cluster, so the clusters' sums are kept in a running Polars aggregation (one
row per cluster, the scores' width wide).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pyarrow.parquet as pq


def iter_rows(cp, columns, batch_rows=262_144):
    """Batches of the saved rows, as {column: numpy array}."""
    for batch in pq.ParquetFile(cp._rows).iter_batches(batch_size=batch_rows,
                                                       columns=list(columns)):
        yield {c: batch.column(c).to_numpy(zero_copy_only=False) for c in columns}


class ScoreMeat:
    """Accumulates the scores' cross-products, by row or by cluster."""

    def __init__(self, width, cluster=None):
        self.width = width
        self.cluster = list(cluster) if cluster else None
        self.M = np.zeros((width, width))
        self.total = np.zeros(width)
        self.n = 0
        self._agg = None

    def add(self, scores, keys=None):
        scores = np.asarray(scores, dtype=float).reshape(len(scores), self.width)
        self.n += len(scores)
        self.total += scores.sum(axis=0)
        if self.cluster is None:
            self.M += scores.T @ scores
            return
        cols = [f"__s{j}" for j in range(self.width)]
        frame = pl.DataFrame({**{c: keys[c] for c in self.cluster},
                              **{c: scores[:, j] for j, c in enumerate(cols)}})
        part = frame.group_by(self.cluster).agg([pl.col(c).sum() for c in cols])
        self._agg = part if self._agg is None else (
            pl.concat([self._agg, part]).group_by(self.cluster)
              .agg([pl.col(c).sum() for c in cols]))

    @property
    def n_clusters(self):
        return None if self.cluster is None else (0 if self._agg is None else self._agg.height)

    def meat(self, center=False):
        """Sum of outer products (of cluster sums); with `center`, of the
        scores less their mean (each cluster's sum less its rows' share)."""
        if self.cluster is None:
            M = self.M
            if center and self.n:
                mu = self.total / self.n
                M = M - self.n * np.outer(mu, mu)
            return M
        if self._agg is None:
            return np.zeros((self.width, self.width))
        S = self._agg.select([f"__s{j}" for j in range(self.width)]).to_numpy()
        return S.T @ S
