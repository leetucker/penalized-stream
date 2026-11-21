"""Fold assignment: a hash of a row's position, or of a column's value.

The fold of a row depends only on its key (its position in the source, or
the value of the fold column) and the seed, never on how the data are split
into files or batches, so a refit on a subset of the rows (as the exact
cross-validation with several fixed effects makes) puts every row in the
same fold as the first pass did.
"""

from __future__ import annotations

import numpy as np
import polars as pl

FOLD = "__ps_fold"
POSITION = "__ps_position"

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)
_HASH_SEED = 0x5EED


def mix64(x: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer, elementwise on uint64 (arithmetic wraps)."""
    x = x + _M1
    x = (x ^ (x >> np.uint64(30))) * _M2
    x = (x ^ (x >> np.uint64(27))) * _M3
    return x ^ (x >> np.uint64(31))


def fold_of(keys: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Folds 0..n_folds-1 of uint64 keys."""
    salt = mix64(np.array([seed], dtype=np.uint64))[0]
    return (mix64(keys.astype(np.uint64, copy=False) ^ salt) % np.uint64(n_folds)).astype(
        np.int64)


def _key_expr(columns: list[str], schema) -> pl.Expr:
    """A uint64 key per row: an integer column's value, else a hash."""
    if len(columns) == 1 and schema[columns[0]].is_integer():
        return pl.col(columns[0]).cast(pl.Int64).cast(pl.UInt64, wrap_numerical=True)
    if len(columns) == 1:
        return pl.col(columns[0]).hash(seed=_HASH_SEED)
    return pl.struct(columns).hash(seed=_HASH_SEED)


def with_folds(lf: pl.LazyFrame, n_folds: int, seed: int,
               columns: list[str] | None) -> pl.LazyFrame:
    """`lf` with the fold column added: by row position when `columns` is
    None, else by the value of those columns (all of a group's rows in one
    fold). A null key is its own value (hashed), so its rows share a fold."""
    schema = lf.collect_schema()

    def fold(s: pl.Series) -> pl.Series:
        return pl.Series(fold_of(s.to_numpy(), n_folds, seed), dtype=pl.Int64)

    if columns is None:
        lf = lf.with_row_index(POSITION)
        key = pl.col(POSITION).cast(pl.UInt64)
        return lf.with_columns(key.map_batches(fold, return_dtype=pl.Int64,
                                               is_elementwise=True).alias(FOLD)).drop(POSITION)
    key = _key_expr(columns, schema)
    if len(columns) == 1 and schema[columns[0]].is_integer():
        key = key.fill_null(np.iinfo(np.uint64).max)
    return lf.with_columns(key.map_batches(fold, return_dtype=pl.Int64,
                                           is_elementwise=True).alias(FOLD))
