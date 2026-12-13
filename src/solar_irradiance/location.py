"""Infer the site location from the measured irradiance itself.

Solar features only need solar time and latitude, and both are written into
a long GHI record:

* **Solar time.** The midpoint of the first and last daylight readings of
  each day is solar noon in clock time. After the equation-of-time
  correction it fixes ``4·longitude − 60·utc_offset``. Longitude and UTC
  offset cannot be told apart from irradiance alone, but every pair with the
  same combination gives *identical* solar geometry. The estimate is
  therefore an "apparent longitude" with ``utc_offset = 0``. If the time zone
  is known, ``longitude = apparent_longitude + 15·utc_offset``.
* **Latitude.** The seasonal swing of solar elevation sets how clear-sky GHI
  varies through the year. Latitude is chosen to maximise the agreement
  between the upper envelope of measured GHI and clear-sky GHI.

The estimate is accepted only when the fit is good; otherwise ``None`` is
returned and the pipeline trains without solar-geometry features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from solar_irradiance.config import Location
from solar_irradiance.data import TARGET, TIMESTAMP
from solar_irradiance.solar import clear_sky_ghi, cos_solar_zenith

logger = logging.getLogger(__name__)

DAYLIGHT_THRESHOLD = 5.0  # W/m²; readings above this count as daylight
MIN_DAYS = 30
MIN_CORRELATION = 0.9


@dataclass(frozen=True)
class LocationEstimate:
    location: Location
    correlation: float
    n_days: int
    noon_spread_minutes: float

    def describe(self) -> str:
        loc = self.location
        return (
            f"latitude {loc.latitude:.2f}°, apparent longitude {loc.longitude:.2f}° "
            f"(UTC offset 0; true longitude = apparent + 15 × time-zone offset), "
            f"envelope correlation {self.correlation:.3f}, {self.n_days} days, "
            f"solar-noon spread ±{self.noon_spread_minutes:.1f} min"
        )


def _equation_of_time_minutes(dates: pd.DatetimeIndex) -> np.ndarray:
    days = np.where(dates.is_leap_year, 366.0, 365.0)
    gamma = 2.0 * np.pi / days * (dates.dayofyear.to_numpy() - 1)
    return 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )


def _apparent_longitude(ts: pd.Series, ghi: np.ndarray) -> tuple[float, float, int]:
    """Median apparent longitude from the daily solar-noon midpoint."""
    hours = (ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0).to_numpy()
    frame = pd.DataFrame(
        {"date": ts.dt.normalize().to_numpy(), "h": hours, "day": ghi > DAYLIGHT_THRESHOLD}
    )
    lit = frame[frame["day"]]
    per_day = lit.groupby("date")["h"].agg(["min", "max", "size"])
    # keep days whose daylight is one contiguous, plausible block
    span = per_day["max"] - per_day["min"]
    per_day = per_day[(span > 6) & (span < 18)]
    if len(per_day) < MIN_DAYS:
        raise ValueError(f"only {len(per_day)} usable days to locate solar noon")
    noon_clock = (per_day["min"] + per_day["max"]) / 2.0
    eot = _equation_of_time_minutes(pd.DatetimeIndex(per_day.index))
    lon = (60.0 * (12.0 - noon_clock.to_numpy()) - eot) / 4.0
    median = float(np.median(lon))
    mad_minutes = float(np.median(np.abs(lon - median))) * 4.0
    return median, mad_minutes, len(per_day)


def _envelope(ts: pd.Series, ghi: np.ndarray, quantile: float = 0.95) -> pd.DataFrame:
    """High quantile of GHI per (week, time-of-day) slot: the clear-sky envelope."""
    frame = pd.DataFrame(
        {
            "week": ts.dt.isocalendar().week.to_numpy().clip(1, 52),
            "slot": (ts.dt.hour * 60 + ts.dt.minute).to_numpy(),
            "ghi": ghi,
        }
    )
    env = frame.groupby(["week", "slot"])["ghi"].quantile(quantile).reset_index()
    return env[env["ghi"] > DAYLIGHT_THRESHOLD]


def infer_location(df: pd.DataFrame) -> LocationEstimate | None:
    """Estimate latitude and apparent longitude from a cleaned dataset."""
    if TIMESTAMP not in df.columns or TARGET not in df.columns:
        logger.warning("cannot infer location: timestamp or GHI column missing")
        return None
    ts = pd.Series(pd.to_datetime(df[TIMESTAMP])).reset_index(drop=True)
    ghi = df[TARGET].to_numpy(float)
    try:
        lon, spread, n_days = _apparent_longitude(ts, ghi)
    except ValueError as exc:
        logger.warning("cannot infer location: %s", exc)
        return None

    env = _envelope(ts, ghi)
    # representative timestamps for each (ISO week, slot): mid-week day of a non-leap year
    base = pd.Timestamp("2019-01-03")  # a Thursday in ISO week 1
    env_ts = (
        base
        + pd.to_timedelta((env["week"].to_numpy() - 1) * 7, unit="D")
        + pd.to_timedelta(env["slot"].to_numpy(), unit="min")
    )
    observed = env["ghi"].to_numpy()

    def score(lat: float) -> float:
        model = clear_sky_ghi(cos_solar_zenith(env_ts, lat, lon, 0.0))
        return float(np.corrcoef(observed, model)[0, 1])

    coarse = np.arange(-66.0, 66.01, 2.0)
    best = coarse[int(np.argmax([score(v) for v in coarse]))]
    fine = np.arange(max(best - 2.0, -66.0), min(best + 2.0, 66.0) + 1e-9, 0.1)
    scores = [score(v) for v in fine]
    lat = float(fine[int(np.argmax(scores))])
    corr = float(max(scores))

    estimate = LocationEstimate(Location(round(lat, 2), round(lon, 2), 0.0), corr, n_days, spread)
    if corr < MIN_CORRELATION:
        logger.warning("location fit rejected (%s)", estimate.describe())
        return None
    logger.info("inferred site location: %s", estimate.describe())
    return estimate
