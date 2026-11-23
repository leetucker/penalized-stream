"""Build the benchmark data from the ACS Public Use Microdata Sample.

    python benchmarks/prepare_acs.py

Downloads (if not already in benchmarks/data/raw/, or $PENALIZED_BENCH_CACHE)
the person records of the 2019-2023 American Community Survey 5-year PUMS from
the Census Bureau,

    https://www2.census.gov/programs-surveys/acs/data/pums/2023/5-Year/csv_pus.zip

(2.2 GB zipped, 10 GB of CSV, 16 million people), and writes the people aged
25 to 64 as benchmarks/data/acs_us_2023_5yr.parquet, in a random order, so
that the first n rows (of those with the outcome) are a simple random sample.
The columns are the examples' (examples/acs_data.py, which this calls).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))
from _harness import CACHE_DIR, DATA_DIR  # noqa: E402
from acs_data import load_acs  # noqa: E402

SOURCE = DATA_DIR / "acs_us_2023_5yr.parquet"


def main(argv=None):
    path = load_acs(national=True, out_dir=DATA_DIR, cache=CACHE_DIR)
    assert path == SOURCE, path
    return path


if __name__ == "__main__":
    print(main())
