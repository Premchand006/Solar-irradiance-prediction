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
* **Latitude, from beam and diffuse irradiance** (preferred). Whenever DNI
  and DHI are recorded, the closure GHI = DNI·cos(z) + DHI gives the zenith
  angle of every sunlit reading directly: cos(z) = (GHI − DHI) / DNI. For a
  given solar time, cos(z) = sin(lat)·sin(decl) + cos(lat)·cos(decl)·cos(H)
  is linear in sin(lat) and cos(lat), so latitude follows from a least-squares
  fit. The time at which the beam components refer can differ from the GHI
  timestamps (Open-Meteo's derived DNI is about 28 minutes behind), so that
  offset is fitted as a nuisance parameter. On ERA5 data at five sites this
  recovers latitude within 0.2° (to the 0.25° grid cell at most sites). DNI
  and DHI are still never used as model features.
* **Latitude, from day length** (fallback). Day length follows from latitude
  and solar declination and barely depends on cloud. The number of daylight
  readings per day is fitted against the astronomical day length for a grid
  of latitudes and sun-elevation thresholds. Near the tropics one degree of
  latitude changes day length by only a few minutes, so with hourly data
  this is typically good to about 1°.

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
from solar_irradiance.solar import declination_and_hour_angle

logger = logging.getLogger(__name__)

DAYLIGHT_THRESHOLD = 5.0  # W/m²; readings above this count as daylight
MIN_DAYS = 60
MAX_DAYLENGTH_RMSE_MINUTES = 30.0
MAX_NOON_SPREAD_MINUTES = 30.0

DNI = "direct_normal_irradiance"
DHI = "diffuse_horizontal_irradiance"
CLOSURE_MIN_DNI = 100.0  # W/m²; weaker beams give a noisy cos(z)
CLOSURE_MIN_SAMPLES = 500
CLOSURE_MAX_RMSE = 0.05  # in cos(z)
CLOSURE_MAX_SHIFT_DEG = 15.0  # search +/- 1 h of beam-time offset


@dataclass(frozen=True)
class LocationEstimate:
    location: Location
    daylength_rmse_minutes: float
    elevation_threshold_deg: float
    n_days: int
    noon_spread_minutes: float
    latitude_method: str = "day length"
    closure_rmse: float | None = None

    def describe(self) -> str:
        loc = self.location
        fit = (
            f"beam/diffuse closure fit RMSE {self.closure_rmse:.3f} in cos(z)"
            if self.latitude_method == "closure"
            else f"monthly day-length fit RMSE {self.daylength_rmse_minutes:.1f} min"
        )
        return (
            f"latitude {loc.latitude:.2f} deg ({self.latitude_method}), apparent longitude "
            f"{loc.longitude:.2f} deg (UTC offset 0; true longitude = apparent + 15 x "
            f"time-zone offset); {fit}, {self.n_days} days, "
            f"solar-noon spread +/-{self.noon_spread_minutes:.1f} min"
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
    method, closure_rmse = "day length", None
    if DNI in df.columns and DHI in df.columns:
        closure = _closure_latitude(
            ts, df[TARGET].to_numpy(float), df[DNI].to_numpy(float), df[DHI].to_numpy(float), lon
        )
        if closure is not None:
            lat, closure_rmse = closure
            method = "closure"

    estimate = LocationEstimate(
        Location(round(lat, 2), round(lon, 2), 0.0),
        rmse,
        threshold,
        len(per_day),
        spread,
        method,
        closure_rmse,
    )
    lat_rejected = method == "day length" and rmse > MAX_DAYLENGTH_RMSE_MINUTES
    if lat_rejected or spread > MAX_NOON_SPREAD_MINUTES:
        logger.warning("location fit rejected: %s", estimate.describe())
        return None
    logger.info("inferred site location: %s", estimate.describe())
    return estimate


def _closure_latitude(
    ts: pd.Series, ghi: np.ndarray, dni: np.ndarray, dhi: np.ndarray, apparent_lon: float
) -> tuple[float, float] | None:
    """Latitude from cos(z) = (GHI - DHI) / DNI, or None if the fit is poor.

    The beam components may refer to a slightly different time than GHI, so
    a constant hour-angle shift is fitted along with latitude.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_z = (ghi - dhi) / dni
    ok = np.isfinite(cos_z) & (dni > CLOSURE_MIN_DNI) & (cos_z > 0.05) & (cos_z <= 1.0)
    if ok.sum() < CLOSURE_MIN_SAMPLES:
        return None
    declination, hour_angle = declination_and_hour_angle(ts[ok], apparent_lon)
    y, sin_d, cos_d = cos_z[ok], np.sin(declination), np.cos(declination)

    def fit(shifts_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # y ~ s*sin(decl) + c*cos(decl)cos(H + shift), solved per shift (normal equations)
        b = cos_d[None, :] * np.cos(hour_angle[None, :] + np.deg2rad(shifts_deg)[:, None])
        a11, a12, a22 = sin_d @ sin_d, b @ sin_d, (b * b).sum(axis=1)
        r1, r2 = sin_d @ y, b @ y
        det = a11 * a22 - a12**2
        s, c = (r1 * a22 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det
        resid = y[None, :] - s[:, None] * sin_d[None, :] - c[:, None] * b
        return np.rad2deg(np.arctan2(s, c)), np.sqrt(np.mean(resid**2, axis=1))

    coarse = np.arange(-CLOSURE_MAX_SHIFT_DEG, CLOSURE_MAX_SHIFT_DEG + 1e-9, 0.25)
    best = coarse[int(np.argmin(fit(coarse)[1]))]
    if abs(best) >= CLOSURE_MAX_SHIFT_DEG:
        logger.info("closure fit skipped: beam-time offset outside +/-1 h")
        return None
    fine = np.arange(best - 0.25, best + 0.25 + 1e-9, 0.01)
    lats, rmses = fit(fine)
    i = int(np.argmin(rmses))
    if rmses[i] > CLOSURE_MAX_RMSE:
        logger.info("closure fit skipped: cos(z) RMSE %.3f", rmses[i])
        return None
    return float(lats[i]), float(rmses[i])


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
