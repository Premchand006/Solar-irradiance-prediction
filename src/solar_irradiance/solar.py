"""Solar geometry and clear-sky irradiance (dependency-free approximations).

Solar position follows the NOAA General Solar Position calculations
(Spencer 1971 Fourier series for declination and equation of time), accurate
to well under a degree, which is ample for feature engineering. Clear-sky GHI
uses the Haurwitz (1945) model, which needs only the zenith angle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cos_solar_zenith(
    timestamps: pd.Series | pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    utc_offset: float = 0.0,
) -> np.ndarray:
    """Cosine of the solar zenith angle for local-standard-time timestamps.

    Negative values mean the sun is below the horizon.
    """
    declination, hour_angle = declination_and_hour_angle(timestamps, longitude, utc_offset)
    lat = np.deg2rad(latitude)
    cos_zenith = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(
        hour_angle
    )
    return np.clip(cos_zenith, -1.0, 1.0)


def declination_and_hour_angle(
    timestamps: pd.Series | pd.DatetimeIndex, longitude: float, utc_offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Solar declination and hour angle in radians for local-standard-time timestamps."""
    ts = pd.DatetimeIndex(timestamps)
    hours = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0 + ts.second.to_numpy() / 3600.0
    doy = ts.dayofyear.to_numpy()
    days_in_year = np.where(ts.is_leap_year, 366.0, 365.0)

    gamma = 2.0 * np.pi / days_in_year * (doy - 1 + (hours - 12.0) / 24.0)
    eq_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )

    true_solar_minutes = hours * 60.0 + eq_time + 4.0 * longitude - 60.0 * utc_offset
    return declination, np.deg2rad(true_solar_minutes / 4.0 - 180.0)


def clear_sky_ghi(cos_zenith: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI in W/m²; zero when the sun is below the horizon."""
    cos_zenith = np.asarray(cos_zenith, dtype=float)
    out = np.zeros_like(cos_zenith)
    up = cos_zenith > 0
    out[up] = 1098.0 * cos_zenith[up] * np.exp(-0.057 / cos_zenith[up])
    return out
