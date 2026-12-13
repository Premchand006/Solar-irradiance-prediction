"""Feature construction shared by training and inference."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from solar_irradiance.config import FeatureSet, Location
from solar_irradiance.data import LEAKY_COLUMNS, TARGET, TIMESTAMP
from solar_irradiance.solar import clear_sky_ghi, cos_solar_zenith

logger = logging.getLogger(__name__)

COS_ZENITH = "cos_zenith"
CLEAR_SKY = "clear_sky_ghi"

# The original notebook excluded these alongside the leaky irradiance components.
_ORIGINAL_EXCLUDED = ("minute", "month")
# Raw calendar fields replaced by cyclical encodings in the engineered set.
# ``year`` is dropped because trees cannot extrapolate it to unseen test years.
_ENGINEERED_EXCLUDED = ("year", "day", "minute")
# Season identifiers. When solar geometry is available it already encodes the
# season physically; the identifiers then let trees memorise each season's
# typical cloudiness, which fails in an unusual year.
_SEASON_IDENTIFIERS = ("month", "day_of_year_sin", "day_of_year_cos", "month_sin", "month_cos")

TEMPERATURE = "ambient_temperature"
HUMIDITY = "relative_humidity"
PRECIPITATION = "liquid_precipitation"


def _cyclical(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def trailing_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weather history from the current and *past* rows only (no look-ahead).

    Sunshine heats the surface: temperature tendency and the daily
    temperature range are classic proxies for clearness (Bristow-Campbell).
    Windows are in clock time, so they work for any sampling interval.
    """
    out = pd.DataFrame(index=df.index)
    if TIMESTAMP not in df.columns:
        return out
    indexed = df.set_index(TIMESTAMP)

    def change(col: str, hours: int) -> np.ndarray:
        series = indexed[col]
        past = series.shift(freq=pd.Timedelta(hours=hours)).reindex(indexed.index)
        return (series - past).to_numpy()

    for col, short in ((TEMPERATURE, "temp"), (HUMIDITY, "rh")):
        if col in indexed.columns:
            out[f"{short}_change_1h"] = change(col, 1)
            out[f"{short}_change_3h"] = change(col, 3)
    if TEMPERATURE in indexed.columns:
        window = indexed[TEMPERATURE].rolling("24h")
        out["temp_range_24h"] = (window.max() - window.min()).to_numpy()
    if HUMIDITY in indexed.columns:
        out["rh_mean_24h"] = indexed[HUMIDITY].rolling("24h").mean().to_numpy()
    if PRECIPITATION in indexed.columns:
        out["rain_sum_24h"] = indexed[PRECIPITATION].rolling("24h").sum().to_numpy()
    return out


def build_features(
    df: pd.DataFrame,
    feature_set: FeatureSet = "engineered",
    location: Location | None = None,
    exclude: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return the model input matrix for a cleaned dataset.

    ``original`` reproduces the notebook's feature selection. ``engineered``
    adds cyclical time-of-day encodings and trailing weather history. With a
    ``location`` it adds solar geometry and clear-sky GHI, which replace the
    season identifiers; without one, a cyclical day-of-year is used.
    ``exclude`` removes further (normalised) column names.
    """
    drop = [TARGET, TIMESTAMP, *LEAKY_COLUMNS]
    out = df.drop(columns=[c for c in drop if c in df.columns])

    if feature_set == "original":
        out = out.drop(columns=[c for c in _ORIGINAL_EXCLUDED if c in out.columns])
    else:
        if "hour" in df.columns:
            minute = df["minute"] if "minute" in df.columns else 0.0
            sin_t, cos_t = _cyclical((df["hour"] + minute / 60.0).to_numpy(float), 24.0)
            out["time_of_day_sin"], out["time_of_day_cos"] = sin_t, cos_t

        if TIMESTAMP in df.columns:
            ts = pd.DatetimeIndex(df[TIMESTAMP])
            doy = ts.dayofyear.to_numpy(float)
            year_len = np.where(ts.is_leap_year, 366.0, 365.0)
            angle = 2.0 * np.pi * (doy - 1) / year_len
            out["day_of_year_sin"], out["day_of_year_cos"] = np.sin(angle), np.cos(angle)
        elif "month" in df.columns:
            sin_m, cos_m = _cyclical(df["month"].to_numpy(float) - 1, 12.0)
            out["month_sin"], out["month_cos"] = sin_m, cos_m

        if location is not None:
            if TIMESTAMP not in df.columns:
                raise ValueError("solar-geometry features need year/month/day/hour columns")
            cosz = cos_solar_zenith(
                df[TIMESTAMP], location.latitude, location.longitude, location.utc_offset
            )
            out[COS_ZENITH] = cosz
            out[CLEAR_SKY] = clear_sky_ghi(cosz)
            out = out.drop(columns=[c for c in _SEASON_IDENTIFIERS if c in out.columns])

        trailing = trailing_weather_features(df)
        for col in trailing.columns:
            out[col] = trailing[col].to_numpy()
        out = out.drop(columns=[c for c in _ENGINEERED_EXCLUDED if c in out.columns])

    unknown = [c for c in exclude if c not in out.columns]
    if unknown:
        logger.warning("exclude: no such feature(s) %s", unknown)
    out = out.drop(columns=[c for c in exclude if c in out.columns])

    non_numeric = out.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        logger.warning("dropping non-numeric columns: %s", non_numeric)
        out = out.drop(columns=non_numeric)
    return out.astype("float32")


def align_features(reference: list[str], X: pd.DataFrame) -> pd.DataFrame:
    """Select ``reference`` columns from ``X`` in the same order.

    Columns missing from ``X`` are added as NaN (XGBoost treats them as
    missing) and reported, instead of silently changing the model's inputs.
    """
    missing = [c for c in reference if c not in X.columns]
    if missing:
        logger.warning("input is missing %d feature(s), filled as NaN: %s", len(missing), missing)
    extra = [c for c in X.columns if c not in reference]
    if extra:
        logger.info("ignoring %d column(s) not used by the model: %s", len(extra), extra)
    return X.reindex(columns=reference).astype("float32")
