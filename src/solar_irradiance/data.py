"""Loading and cleaning of the 15-minute solar/weather dataset.

Raw column names carry units in parentheses, e.g.
``GlobalHorizontalIrradiance(GHI)(W/m²)``. Unit symbols such as ``²``, ``³``,
``°`` and ``µ`` are frequently mangled by encoding round-trips, so columns are
normalised to snake_case names *without* units, e.g.
``global_horizontal_irradiance``. Matching on these names is robust to
encoding damage.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

TARGET = "global_horizontal_irradiance"

# DNI and DHI are components of GHI (GHI = DNI·cos(zenith) + DHI). They are
# measured simultaneously with the target, so using them as inputs is leakage.
LEAKY_COLUMNS: tuple[str, ...] = (
    "direct_normal_irradiance",
    "diffuse_horizontal_irradiance",
)

TIME_COLUMNS: tuple[str, ...] = ("year", "month", "day", "hour", "minute")
TIMESTAMP = "timestamp"

_ENCODINGS = ("utf-8", "cp1252", "latin-1")


def to_snake_case(name: str) -> str:
    """Normalise a raw column name to a unit-free snake_case identifier.

    >>> to_snake_case("GlobalHorizontalIrradiance(GHI)(W/m²)")
    'global_horizontal_irradiance'
    >>> to_snake_case("ParticulateMatter2.5(µg/m³)")
    'particulate_matter2_5'
    """
    base = name.split("(", 1)[0].strip().replace(".", "_")
    base = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", base)
    base = re.sub(r"[^0-9A-Za-z]+", "_", base)
    return base.strip("_").lower()


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV, falling back through common encodings."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"data file not found: {path}")
    for encoding in _ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"could not decode {path} with any of {_ENCODINGS}")  # pragma: no cover


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case and reject collisions."""
    mapping = {col: to_snake_case(str(col)) for col in df.columns}
    renamed = list(mapping.values())
    duplicates = sorted({c for c in renamed if renamed.count(c) > 1})
    if duplicates:
        raise ValueError(f"columns collide after normalisation: {duplicates}")
    return df.rename(columns=mapping)


def add_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Build a ``timestamp`` column from year/month/day/hour[/minute] when present."""
    if TIMESTAMP in df.columns:
        df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP])
        return df
    if not {"year", "month", "day", "hour"}.issubset(df.columns):
        return df
    parts = df[["year", "month", "day", "hour"]].copy()
    parts["minute"] = df["minute"] if "minute" in df.columns else 0
    df[TIMESTAMP] = pd.to_datetime(parts, errors="coerce")
    n_bad = int(df[TIMESTAMP].isna().sum())
    if n_bad:
        logger.warning("dropping %d rows with invalid date components", n_bad)
        df = df.loc[df[TIMESTAMP].notna()]
    return df


def load_dataset(
    path: str | Path, max_interpolation_gap: int = 4, *, require_target: bool = True
) -> pd.DataFrame:
    """Load, normalise, order and clean one dataset split.

    * Rows are sorted chronologically (when a timestamp can be built) and
      duplicate timestamps are dropped, so interpolation and time-series CV
      operate on a true time axis.
    * Only **feature** gaps of up to ``max_interpolation_gap`` consecutive
      steps are linearly interpolated. Rows with a missing target are dropped,
      never imputed: imputed labels would be scored as if they were measured.
    * With ``require_target=False`` (inference) the target column is optional
      and no rows are dropped because of it.
    """
    df = normalise_columns(read_csv(path))
    if require_target and TARGET not in df.columns:
        raise KeyError(f"target column {TARGET!r} not found in {path}; columns: {list(df.columns)}")

    df = add_timestamp(df)
    if TIMESTAMP in df.columns:
        df = df.sort_values(TIMESTAMP, kind="stable")
        n_before = len(df)
        df = df.drop_duplicates(subset=TIMESTAMP, keep="first")
        if len(df) < n_before:
            logger.warning("dropped %d duplicate timestamps", n_before - len(df))
    df = df.reset_index(drop=True)

    numeric = [c for c in df.columns if c != TIMESTAMP]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")

    features = [c for c in numeric if c != TARGET]
    if max_interpolation_gap > 0 and features:
        df[features] = df[features].interpolate(
            method="linear", limit=max_interpolation_gap, limit_area="inside"
        )

    n_missing_target = int(df[TARGET].isna().sum()) if require_target else 0
    if n_missing_target:
        logger.info("dropping %d rows with missing target", n_missing_target)
        df = df.loc[df[TARGET].notna()].reset_index(drop=True)

    logger.info("loaded %s: %d rows x %d columns", Path(path).name, *df.shape)
    return df
