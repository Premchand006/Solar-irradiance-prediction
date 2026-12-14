"""Infer the site's solar time and latitude from the measured irradiance itself.

Solar-geometry features only need two things, and both are written into a
long GHI record:

* **Solar time.** The irradiance-weighted time centroid of each day,
  sum(t·GHI) / sum(GHI), is solar noon in clock time. For a day that is
  symmetric about noon this holds at any sampling rate. After the
  equation-of-time correction it fixes ``4·longitude − 60·utc_offset``.
  Longitude and UTC offset cannot be separated from irradiance, but every
  pair with the same combination gives *identical* solar geometry. The
  estimate is therefore reported as an "apparent longitude" with
  ``utc_offset = 0``. It also absorbs any timestamp convention of the data
  (for example interval-start labels), which is what the features need.
* **Latitude.** Day length follows from latitude and solar declination,
  and is nearly independent of cloud and aerosol. The number of daylight
  readings per day is fitted against the astronomical day length for a
  grid of latitudes and of the sun-elevation threshold at which readings
  exceed ``DAYLIGHT_THRESHOLD``. With coarse (e.g. hourly) sampling each
  day is quantised, but sunrise drifts through the year, so the mean is
  unbiased.

The estimate is accepted only when the fit is good. Otherwise ``None`` is
returned and the pipeline trains without solar-geometry features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from solar_irradiance.config import Location
from solar_irradiance.data import TARGET, TIMESTAMP

logger = logging.getLogger(__name__)

DAYLIGHT_THRESHOLD = 5.0  # W/m²; readings above this count as daylight
MIN_DAYS = 60
MAX_DAYLENGTH_RMSE_MINUTES = 30.0
MAX_NOON_SPREAD_MINUTES = 30.0


@dataclass(frozen=True)
class LocationEstimate:
    location: Location
    daylength_rmse_minutes: float
    elevation_threshold_deg: float
    n_days: int
    noon_spread_minutes: float

    def describe(self) -> str:
        loc = self.location
        return (
            f"latitude {loc.latitude:.1f} deg, apparent longitude {loc.longitude:.2f} deg "
            f"(UTC offset 0; true longitude = apparent + 15 x time-zone offset); "
            f"monthly day-length fit RMSE {self.daylength_rmse_minutes:.1f} min, "
            f"{self.n_days} days, solar-noon spread +/-{self.noon_spread_minutes:.1f} min"
        )


def _gamma(dates: pd.DatetimeIndex) -> np.ndarray:
    days = np.where(dates.is_leap_year, 366.0, 365.0)
    return 2.0 * np.pi / days * (dates.dayofyear.to_numpy() - 1)


def _equation_of_time_minutes(dates: pd.DatetimeIndex) -> np.ndarray:
    g = _gamma(dates)
    return 229.18 * (
        0.000075
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )


def _declination(dates: pd.DatetimeIndex) -> np.ndarray:
    g = _gamma(dates)
    return (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )


def _daily_table(ts: pd.Series, ghi: np.ndarray) -> pd.DataFrame:
    """Per complete day: weighted noon centroid and hours with daylight readings."""
    hours = (ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0).to_numpy()
    step_hours = float(np.median(np.diff(ts.to_numpy()) / np.timedelta64(1, "h")))
    weight = np.clip(ghi, 0.0, None)
    frame = pd.DataFrame(
        {
            "date": ts.dt.normalize().to_numpy(),
            "w": weight,
            "wh": weight * hours,
            "lit": ghi > DAYLIGHT_THRESHOLD,
        }
    )
    per_day = frame.groupby("date").agg(
        w=("w", "sum"), wh=("wh", "sum"), n_lit=("lit", "sum"), n=("lit", "size")
    )
    expected = round(24.0 / step_hours)
    lit_fraction = per_day["n_lit"] / per_day["n"]
    per_day = per_day[(per_day["n"] == expected) & (lit_fraction > 0.2) & (lit_fraction < 0.8)]
    return per_day.assign(
        noon=per_day["wh"] / per_day["w"], lit_hours=per_day["n_lit"] * step_hours
    )


def _fit_latitude(per_day: pd.DataFrame) -> tuple[float, float, float]:
    """Grid-fit latitude and elevation threshold to monthly mean day length."""
    dates = pd.DatetimeIndex(per_day.index)
    monthly = (
        per_day.assign(decl=_declination(dates))
        .groupby([dates.year, dates.month])[["lit_hours", "decl"]]
        .mean()
    )
    observed = monthly["lit_hours"].to_numpy()
    decl = monthly["decl"].to_numpy()

    lats = np.deg2rad(np.arange(-66.0, 66.01, 0.1))[:, None, None]
    thresholds = np.deg2rad(np.arange(-1.0, 12.01, 0.25))[None, :, None]
    d = decl[None, None, :]
    cos_h = (np.sin(thresholds) - np.sin(lats) * np.sin(d)) / (np.cos(lats) * np.cos(d))
    day_length = 2.0 * np.rad2deg(np.arccos(np.clip(cos_h, -1.0, 1.0))) / 15.0
    mse = ((day_length - observed[None, None, :]) ** 2).mean(axis=2)
    i, j = np.unravel_index(int(np.argmin(mse)), mse.shape)
    rmse_minutes = float(np.sqrt(mse[i, j])) * 60.0
    return float(np.rad2deg(lats[i, 0, 0])), float(np.rad2deg(thresholds[0, j, 0])), rmse_minutes


def infer_location(df: pd.DataFrame) -> LocationEstimate | None:
    """Estimate latitude and apparent longitude from a cleaned dataset."""
    if TIMESTAMP not in df.columns or TARGET not in df.columns:
        logger.warning("cannot infer location: timestamp or GHI column missing")
        return None
    ts = pd.Series(pd.to_datetime(df[TIMESTAMP])).reset_index(drop=True)
    per_day = _daily_table(ts, df[TARGET].to_numpy(float))
    if len(per_day) < MIN_DAYS:
        logger.warning("cannot infer location: only %d usable days", len(per_day))
        return None

    eot = _equation_of_time_minutes(pd.DatetimeIndex(per_day.index))
    lon_per_day = (60.0 * (12.0 - per_day["noon"].to_numpy()) - eot) / 4.0
    lon = float(np.median(lon_per_day))
    spread = float(np.median(np.abs(lon_per_day - lon))) * 4.0

    lat, threshold, rmse = _fit_latitude(per_day)
    estimate = LocationEstimate(
        Location(round(lat, 1), round(lon, 2), 0.0), rmse, threshold, len(per_day), spread
    )
    if rmse > MAX_DAYLENGTH_RMSE_MINUTES or spread > MAX_NOON_SPREAD_MINUTES:
        logger.warning("location fit rejected: %s", estimate.describe())
        return None
    logger.info("inferred site location: %s", estimate.describe())
    return estimate


def solar_noon_offset_minutes(
    timestamps: pd.Series, ghi: np.ndarray, location: Location
) -> float | None:
    """Median minutes by which the irradiance's daily centre follows solar noon.

    Solar noon is computed for ``location``. A value near zero means the
    irradiance is aligned with its timestamps. Negative means it peaks early.
    Returns ``None`` with fewer than a week of usable days.
    """
    ts = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    per_day = _daily_table(ts, np.asarray(ghi, dtype=float))
    if len(per_day) < 7:
        return None
    eot = _equation_of_time_minutes(pd.DatetimeIndex(per_day.index))
    noon = 12.0 + location.utc_offset - location.longitude / 15.0 - eot / 60.0
    return float(np.median(per_day["noon"].to_numpy() - noon)) * 60.0
