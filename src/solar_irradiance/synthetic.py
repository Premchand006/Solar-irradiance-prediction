"""Synthetic dataset with the same schema as the real data.

Used for tests and for trying the pipeline without the (non-redistributable)
measurement data. The physics is deliberately simple: Haurwitz clear-sky GHI
attenuated by an autocorrelated cloud-cover process that also drives
humidity, precipitation and particulate levels. Results on synthetic data
say nothing about real-world accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from solar_irradiance.solar import clear_sky_ghi, cos_solar_zenith

# Raw column names as they appear in the source CSVs (units included).
GHI = "GlobalHorizontalIrradiance(GHI)(W/m²)"
DNI = "DirectNormalIrradiance(DNI)(W/m²)"
DIF = "DiffuseHorizontalIrradiance(DIF)(W/m²)"


def make_synthetic_dataset(
    start: str = "2020-01-01",
    days: int = 30,
    *,
    freq_minutes: int = 15,
    latitude: float = 20.0,
    longitude: float = 78.0,
    utc_offset: float = 5.5,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24 * 60 // freq_minutes, freq=f"{freq_minutes}min")
    n = len(ts)

    cosz = cos_solar_zenith(ts, latitude, longitude, utc_offset)
    clear = clear_sky_ghi(cosz)

    # AR(1) cloud cover in [0, 1] with roughly half-day persistence.
    phi = np.exp(-freq_minutes / 360.0)
    shocks = rng.normal(0.0, np.sqrt(1 - phi**2), n)
    latent = np.empty(n)
    latent[0] = shocks[0]
    for i in range(1, n):
        latent[i] = phi * latent[i - 1] + shocks[i]
    cloud = 1.0 / (1.0 + np.exp(-1.5 * latent))

    kt = 1.0 - 0.75 * cloud**3.4  # Kasten–Czeplak cloud attenuation
    ghi = np.clip(clear * kt + rng.normal(0.0, 8.0, n) * (clear > 0), 0.0, None)
    dif = np.clip(ghi * (0.15 + 0.7 * cloud), 0.0, ghi)
    dni = np.where(cosz > 0.05, (ghi - dif) / np.maximum(cosz, 0.05), 0.0)

    hour_frac = ts.hour + ts.minute / 60.0
    temp = 24 + 8 * np.sin(2 * np.pi * (hour_frac - 9) / 24) - 4 * cloud + rng.normal(0, 1, n)
    humidity = np.clip(35 + 50 * cloud - 0.8 * (temp - 24) + rng.normal(0, 4, n), 5, 100)
    rain = np.where(cloud > 0.85, rng.gamma(1.5, 0.6, n), 0.0)
    pm25 = np.clip(40 - 20 * cloud - 6 * (rain > 0) + rng.normal(0, 5, n), 1, None)
    pm10 = np.clip(pm25 * 1.8 + rng.normal(0, 6, n), 2, None)
    wind = np.abs(2.5 + 2 * cloud + rng.normal(0, 1, n))

    return pd.DataFrame(
        {
            "year": ts.year,
            "month": ts.month,
            "day": ts.day,
            "hour": ts.hour,
            "minute": ts.minute,
            GHI: ghi.round(1),
            DNI: dni.round(1),
            DIF: dif.round(1),
            "AmbientTemperature(°C)": temp.round(2),
            "RelativeHumidity(%)": humidity.round(1),
            "WindSpeed(m/s)": wind.round(2),
            "WindSpeed100m(m/s)": (wind * 1.6).round(2),
            "WindDirection(degrees)": rng.uniform(0, 360, n).round(0),
            "LiquidPrecipitation(kg/m²)": rain.round(2),
            "ParticulateMatter2.5(µg/m³)": pm25.round(1),
            "ParticulateMatter10(µg/m³)": pm10.round(1),
            "SurfacePressure(hPa)": (1008 + rng.normal(0, 2, n)).round(1),
        }
    )
