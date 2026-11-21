"""Simulated sparse linear model, written to Parquet in chunks.

x_j are AR(1) across columns (corr rho^|i-j|) with uneven means and scales;
10 coefficients are nonzero. A ``cluster`` column groups consecutive rows,
as in a panel.

    python simulate.py OUT_DIR N_ROWS N_COVARIATES [--seed S]
"""

import argparse
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def true_coefficients(k):
    beta = np.zeros(k)
    idx = np.linspace(0, k - 1, min(10, k)).astype(int)
    beta[idx] = np.array([1.0, -0.8, 0.6, -0.5, 0.4, -0.3, 0.25, -0.2, 0.15, -0.1])[: len(idx)]
    return beta


def column_scales(k, rng):
    return rng.uniform(0.5, 3.0, k), rng.uniform(-2.0, 5.0, k)


def write(out_dir, n, k, seed=0, chunk=1_000_000, rho=0.5, sigma=3.0,
          rows_per_cluster=50, files=1):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale, loc = column_scales(k, rng)
    beta = true_coefficients(k)
    names = [f"x{j}" for j in range(k)]
    schema = pa.schema([(nm, pa.float64()) for nm in names]
                       + [("y", pa.float64()), ("cluster", pa.int64())])
    per_file = -(-n // files)
    row = 0
    for fi in range(files):
        path = os.path.join(out_dir, f"part-{fi:03d}.parquet")
        with pq.ParquetWriter(path, schema, compression="snappy") as w:
            end = min(n, row + per_file)
            while row < end:
                m = min(chunk, end - row)
                e = rng.standard_normal((m, k))
                X = np.empty((m, k))
                X[:, 0] = e[:, 0]
                c = np.sqrt(1 - rho * rho)
                for j in range(1, k):
                    X[:, j] = rho * X[:, j - 1] + c * e[:, j]
                Xs = X * scale + loc
                # beta applies to the standardized covariates: comparable effects
                y = 1.5 + X @ beta + sigma * rng.standard_normal(m)
                arrays = [pa.array(Xs[:, j]) for j in range(k)]
                arrays += [pa.array(y),
                           pa.array(np.arange(row, row + m) // rows_per_cluster)]
                w.write_table(pa.Table.from_arrays(arrays, schema=schema),
                              row_group_size=min(m, 500_000))
                row += m
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("n", type=int)
    ap.add_argument("k", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--files", type=int, default=1)
    a = ap.parse_args()
    write(a.out_dir, a.n, a.k, seed=a.seed, files=a.files)
