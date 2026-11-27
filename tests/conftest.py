"""Shared fixtures: simulated panels and a runner for R reference scripts."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from .r_config import r_environment, rscript_command


def _pyfixest_version():
    import pyfixest
    return tuple(int(v) for v in pyfixest.__version__.split(".")[:2])


# pyfixest 0.70 reads the bracketed IV syntax `y ~ x + [d ~ z] | fe`; Python 3.10
# installs 0.60, which reads only `y ~ x | fe | d ~ z`
BRACKETED_IV = _pyfixest_version() >= (0, 70)


@pytest.fixture(scope="session")
def run_r():
    """Run an R script with the configured R (tests/r_config.py); skip without it."""
    command = rscript_command()
    if command is None:
        pytest.skip("R is not available (see r_config.example.toml)")

    def run(script: str, workdir: Path):
        # R reads a backslash in a string as an escape: give it Windows paths
        # with forward slashes
        script = script.replace(str(workdir), Path(workdir).as_posix())
        path = Path(workdir) / "reference.R"
        path.write_text(script)
        out = subprocess.run([*command, str(path)], capture_output=True, text=True,
                             env=r_environment())
        if out.returncode != 0:
            missing = re.search(r"there is no package called .(\w+).", out.stderr)
            if missing:
                pytest.skip(f"R has no {missing.group(1)} package")
            raise RuntimeError(f"R failed:\n{out.stderr[-3000:]}")
        return out.stdout

    return run


def simulate_panel(n=6000, k=12, seed=0, n_groups=120, n_firms=20, scale=True):
    """A panel with two fixed effects, correlated covariates of uneven scale
    and mean, and a sparse outcome."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, n_groups, n)
    h = rng.integers(0, n_firms, n)
    e = rng.standard_normal((n, k))
    X = np.empty((n, k))
    X[:, 0] = e[:, 0]
    for j in range(1, k):
        X[:, j] = 0.5 * X[:, j - 1] + np.sqrt(0.75) * e[:, j]
    X += 0.02 * g[:, None] - 0.03 * h[:, None]
    if scale:
        X = X * rng.uniform(0.5, 3.0, k) + rng.uniform(-2.0, 5.0, k)
    beta = np.zeros(k)
    idx = [j for j in (0, 3, 6, 9) if j < k]
    beta[idx] = [0.8, -0.5, 0.3, -0.2][:len(idx)]
    y = 2.0 + X @ beta + 0.03 * g + 0.05 * h + 1.5 * rng.standard_normal(n)
    w = rng.uniform(0.5, 2.0, n)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)}
                      | {"y": y, "g": g, "h": h, "w": w})
    rhs = " + ".join(f"x{j}" for j in range(k))
    return df, rhs


def demean(df, cols, groups, weights=None):
    """Columns less their (weighted) projection on the fixed-effect dummies."""
    V = df.select(cols).to_numpy()
    w = np.ones(len(df)) if weights is None else df[weights].to_numpy()
    blocks = []
    for gname in groups:
        codes = np.unique(df[gname].to_numpy(), return_inverse=True)[1]
        D = np.zeros((len(df), codes.max() + 1))
        D[np.arange(len(df)), codes] = 1.0
        blocks.append(D)
    D = np.column_stack(blocks)
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(D * sw, V * sw, rcond=None)[0]
    return V - D @ coef


@pytest.fixture
def workdir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)
