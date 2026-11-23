"""American Community Survey microdata for the examples and the benchmarks.

    from acs_data import load_acs
    path = load_acs()                    # California, 2023 1-year file (70 MB download)
    path = load_acs(state="oh")          # another state
    path = load_acs(national=True)       # the 2019-2023 5-year file for the US (2.2 GB)

Downloads the person records of the Census Bureau's Public Use Microdata
Sample (PUMS) once, into examples/data/raw/ (or $PENALIZED_ACS_CACHE), and
writes the people aged 25 to 64 to a Parquet file beside it, in a random
order (so the first n rows are a simple random sample of n). Returns the
path of the Parquet file.

The outcomes:

    log_wage       log of hourly wage and salary income in 2023 dollars:
                   annual wages / (usual hours per week x weeks worked),
                   for those with wages, kept between $2 and $500 an hour
                   (null otherwise)
    employed       0/1: at work or with a job (ESR 1, 2, 4, 5)
    in_labor_force 0/1: employed or looking for work

The predictors, all as small integer codes (enter them as C(name)); 0 is
"not applicable" where the Census leaves the field blank:

    age, female, race (RAC1P), hispanic (HISP, detailed origin),
    marital (MAR), nativity, citizen (CIT), entry_decade (DECADE),
    birthplace (POBP, state or country), language (LANP, spoken at home),
    english (ENG), education (SCHL, 24 levels), schooling (years, from
    SCHL), degree_field (FOD1P), enrolled (SCH), the six disability items
    (hearing, vision, cognitive, ambulatory, self_care, independent_living),
    military (MIL), moved (MIG, a year ago), gave_birth (FER, last year),
    relationship (RELSHIPP, to the householder), the seven coverage types
    (insurance_employer ... insurance_va: HINS1-7), ancestry (ANC1P),
    birth_quarter (QTRBIR), state, puma_id (the PUMA, unique across states);

and the job's, for the wage models only (they say whether someone works):

    occupation (OCCP), industry (INDP), worker_class (COW), hours (WKHP),
    weeks (WKWN), commute_minutes (JWMNP), commute_mode (JWTRNS).

`weight` is the person weight (PWGTP).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("PENALIZED_ACS_CACHE", HERE / "data" / "raw"))
URL = "https://www2.census.gov/programs-surveys/acs/data/pums/2023/{kind}/csv_p{who}.zip"

RAW_COLUMNS = ["SERIALNO", "STATE", "PUMA", "PWGTP", "ADJINC", "AGEP", "SEX", "RAC1P",
               "HISP", "MAR", "NATIVITY", "CIT", "DECADE", "POBP", "LANP", "ENG", "SCHL",
               "FOD1P", "SCH", "DEAR", "DEYE", "DREM", "DPHY", "DDRS", "DOUT", "MIL", "MIG",
               "FER", "RELSHIPP", "HINS1", "HINS2", "HINS3", "HINS4", "HINS5", "HINS6",
               "HINS7", "ANC1P", "QTRBIR", "OCCP", "INDP", "COW", "WKHP", "WKWN", "JWMNP",
               "JWTRNS", "WAGP", "ESR"]

# the predictors, by what they describe
PERSON = ["age", "female", "race", "hispanic", "marital", "nativity", "citizen",
          "entry_decade", "birthplace", "language", "english", "relationship", "ancestry"]
SCHOOL = ["education", "degree_field", "enrolled"]
HEALTH = ["hearing", "vision", "cognitive", "ambulatory", "self_care", "independent_living",
          "insurance_employer", "insurance_direct", "insurance_medicare",
          "insurance_medicaid", "insurance_tricare", "insurance_va", "insurance_ihs"]
OTHER = ["military", "moved", "gave_birth"]
JOB = ["occupation", "industry", "worker_class", "hours", "weeks", "commute_minutes",
       "commute_mode"]
PREDICTORS = PERSON + SCHOOL + HEALTH + OTHER
WAGE_PREDICTORS = PREDICTORS + JOB


def rhs(names) -> str:
    """The right-hand side with every predictor as a categorical."""
    return " + ".join(f"C({nm})" for nm in names)


# some of SCHL's 24 levels, for reading coefficients (the reference is 1, no schooling)
EDUCATION = {9: "grade 6", 13: "grade 10", 16: "high school diploma", 17: "GED",
             19: "some college, 1+ years", 20: "associate's degree", 21: "bachelor's degree",
             22: "master's degree", 23: "professional degree", 24: "doctorate"}

# years of schooling for each SCHL code (1-24)
_YEARS = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7, 11: 8, 12: 9, 13: 10,
          14: 11, 15: 11, 16: 12, 17: 12, 18: 12, 19: 13, 20: 14, 21: 16, 22: 18, 23: 19,
          24: 20}


def _code(name, alias, dtype=pl.Int16):
    return pl.col(name).fill_null(0).cast(dtype).alias(alias)


def build(lf: pl.LazyFrame) -> pl.LazyFrame:
    """The examples' columns from the PUMS person records (25 to 64)."""
    age = pl.col("AGEP")
    wage = pl.col("WAGP") * pl.col("ADJINC") / 1e6
    hourly = wage / (pl.col("WKHP") * pl.col("WKWN"))
    esr = pl.col("ESR")
    yes = [_code(c, a, pl.Int8) for c, a in
           zip(["DEAR", "DEYE", "DREM", "DPHY", "DDRS", "DOUT"], HEALTH[:6], strict=True)]
    cover = [(pl.col(f"HINS{j}") == 1).cast(pl.Int8).alias(a)
             for j, a in zip(range(1, 8), HEALTH[6:], strict=True)]
    return (lf.select(RAW_COLUMNS)
              .filter((age >= 25) & (age <= 64))
              .select(
                  pl.col("SERIALNO").cast(pl.Utf8).alias("serialno"),
                  pl.col("STATE").cast(pl.Int16).alias("state"),
                  (pl.col("STATE").cast(pl.Int32) * 100_000 + pl.col("PUMA").cast(pl.Int32))
                  .alias("puma_id"),
                  pl.col("PWGTP").cast(pl.Float64).alias("weight"),
                  pl.when((pl.col("WAGP") > 0) & hourly.is_between(2, 500))
                  .then(hourly.log()).otherwise(None).alias("log_wage"),
                  esr.is_in([1, 2, 4, 5]).cast(pl.Int8).alias("employed"),
                  esr.is_in([1, 2, 3, 4, 5]).cast(pl.Int8).alias("in_labor_force"),
                  age.cast(pl.Int16).alias("age"),
                  (pl.col("SEX") == 2).cast(pl.Int8).alias("female"),
                  _code("RAC1P", "race", pl.Int8),
                  _code("HISP", "hispanic", pl.Int8),
                  _code("MAR", "marital", pl.Int8),
                  _code("NATIVITY", "nativity", pl.Int8),
                  _code("CIT", "citizen", pl.Int8),
                  _code("DECADE", "entry_decade", pl.Int8),
                  _code("POBP", "birthplace"),
                  _code("LANP", "language"),
                  _code("ENG", "english", pl.Int8),
                  _code("RELSHIPP", "relationship", pl.Int8),
                  _code("ANC1P", "ancestry"),
                  _code("SCHL", "education", pl.Int8),
                  pl.col("SCHL").replace_strict(_YEARS, default=None).cast(pl.Float64)
                  .alias("schooling"),
                  _code("FOD1P", "degree_field"),
                  _code("SCH", "enrolled", pl.Int8),
                  *yes, *cover,
                  _code("MIL", "military", pl.Int8),
                  _code("MIG", "moved", pl.Int8),
                  _code("FER", "gave_birth", pl.Int8),
                  _code("QTRBIR", "birth_quarter", pl.Int8),
                  _code("OCCP", "occupation"),
                  _code("INDP", "industry"),
                  _code("COW", "worker_class", pl.Int8),
                  _code("WKHP", "hours", pl.Int8),
                  _code("WKWN", "weeks", pl.Int8),
                  _code("JWMNP", "commute_minutes"),
                  _code("JWTRNS", "commute_mode", pl.Int8),
              ))


def _download(url, path):
    if path.exists():
        return
    print(f"downloading {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(part), url], check=True)
    part.rename(path)


def load_acs(state: str = "ca", national: bool = False, out_dir=None, cache=None) -> Path:
    """The Parquet file of people 25 to 64, built on first use (see the
    module's docstring). `state`: a two-letter postal code (the 2023 1-year
    file of that state); `national`: the 2019-2023 5-year file for the US;
    `out_dir`: where the Parquet file goes (default examples/data); `cache`:
    where the download goes (default examples/data/raw, or
    $PENALIZED_ACS_CACHE)."""
    who, kind = ("us", "5-Year") if national else (state.lower(), "1-Year")
    tag = f"{who}_2023_{'5yr' if national else '1yr'}"
    out_dir = Path(out_dir) if out_dir is not None else HERE / "data"
    out = out_dir / f"acs_{tag}.parquet"
    if out.exists():
        return out
    zpath = Path(cache if cache is not None else CACHE) / f"csv_p{tag}.zip"
    _download(URL.format(kind=kind, who=who), zpath)
    tmp = out_dir / f"csv_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = []
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        for n in names:
            if not (tmp / n).exists():
                print(f"extracting {n}", flush=True)
                z.extract(n, tmp)
    for n in names:
        lf = pl.scan_csv(tmp / n, schema_overrides={"SERIALNO": pl.Utf8, "PUMA": pl.Utf8,
                                                    "STATE": pl.Utf8},
                         infer_schema_length=10_000)
        part = tmp / (n[:-4] + ".parquet")
        build(lf).sink_parquet(part)
        parts.append(part)
    frame = pl.concat([pl.read_parquet(p) for p in parts])
    frame = frame.sample(fraction=1.0, shuffle=True, seed=20261122)
    frame.write_parquet(out, row_group_size=250_000)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{frame.height:,} people aged 25-64 -> {out} ({time.time() - t0:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    import sys
    print(load_acs(national="--national" in sys.argv))
