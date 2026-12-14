"""Download a training dataset from Open-Meteo (no API key required).

Weather and irradiance come from the Open-Meteo historical archive, pinned
to the ECMWF ERA5 reanalysis (hourly). The pin matters. Open-Meteo's default
"best match" serves the *operational* ECMWF IFS analysis where available, and
that model is upgraded over time. At Bhadla its clear-sky midday irradiance
jumped by about 7% in 2026, a step change that no model trained on earlier
years can learn. A reanalysis uses one frozen model version for its whole
record, so it is homogeneous in time. Beyond the original schema, the download adds
total/low/mid/high cloud cover, column water vapour and dew point. Clouds
and water vapour are the main drivers of surface irradiance after sun
geometry. PM2.5 and PM10 come from the Open-Meteo air-quality
API (Copernicus CAMS), whose global history starts in mid-2022. Columns are
written with the same unit-bearing names as the original dataset, so the
files load through the normal pipeline.

Irradiance uses the plain hourly variables, not the ``*_instant`` ones. On
ERA5 the plain values are centred on their timestamps: their daily centre
matches computed solar noon within a few minutes in every season. Open-Meteo
derives the ``*_instant`` values from them, and those peak about 25 minutes
before solar noon, which would misalign irradiance with the weather variables
and the solar geometry. After every download, ``solar_noon_offset_minutes``
measures the alignment and a warning is logged if it is off by more than
``MAX_NOON_OFFSET_MINUTES``.

Data: Open-Meteo (CC BY 4.0), containing modified Copernicus Climate Change
Service (ERA5) and Copernicus Atmosphere Monitoring Service (CAMS) information.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from solar_irradiance.config import Location
from solar_irradiance.location import solar_noon_offset_minutes

logger = logging.getLogger(__name__)

MAX_NOON_OFFSET_MINUTES = 10.0
GHI_COLUMN = "GlobalHorizontalIrradiance(GHI)(W/m²)"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Open-Meteo variable -> column name in the original dataset schema
WEATHER_VARIABLES: dict[str, str] = {
    "shortwave_radiation": "GlobalHorizontalIrradiance(GHI)(W/m²)",
    "direct_normal_irradiance": "DirectNormalIrradiance(DNI)(W/m²)",
    "diffuse_radiation": "DiffuseHorizontalIrradiance(DIF)(W/m²)",
    "temperature_2m": "AmbientTemperature(°C)",
    "relative_humidity_2m": "RelativeHumidity(%)",
    "wind_speed_10m": "WindSpeed(m/s)",
    "wind_speed_100m": "WindSpeed100m(m/s)",
    "wind_direction_10m": "WindDirection(degrees)",
    "rain": "LiquidPrecipitation(kg/m²)",  # mm of rain == kg/m²
    "surface_pressure": "SurfacePressure(hPa)",
    "cloud_cover": "CloudCover(%)",
    "cloud_cover_low": "CloudCoverLow(%)",
    "cloud_cover_mid": "CloudCoverMid(%)",
    "cloud_cover_high": "CloudCoverHigh(%)",
    "total_column_integrated_water_vapour": "PrecipitableWater(kg/m²)",
    "dew_point_2m": "DewPoint(°C)",
}
AIR_QUALITY_VARIABLES: dict[str, str] = {
    "pm2_5": "ParticulateMatter2.5(µg/m³)",
    "pm10": "ParticulateMatter10(µg/m³)",
}


def _get_json(url: str, params: dict[str, str], retries: int = 4) -> dict:
    query = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(query, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code == 429 or exc.code >= 500:
                wait = 10 * 2**attempt
                logger.warning("HTTP %d from Open-Meteo, retrying in %ds", exc.code, wait)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Open-Meteo request failed ({exc.code}): {body}") from exc
        except urllib.error.URLError as exc:
            if attempt == retries - 1:
                raise
            logger.warning("network error (%s), retrying", exc.reason)
            time.sleep(5 * 2**attempt)
    raise RuntimeError("Open-Meteo request failed after retries")


def _fetch(
    url: str, variables: dict[str, str], common: dict[str, str], **extra: str
) -> pd.DataFrame:
    payload = _get_json(url, {**common, **extra, "hourly": ",".join(variables)})
    hourly = payload["hourly"]
    frame = pd.DataFrame({name: hourly[var] for var, name in variables.items()})
    frame.index = pd.to_datetime(hourly["time"])
    frame.attrs["utc_offset_hours"] = payload.get("utc_offset_seconds", 0) / 3600.0
    return frame


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks, cursor = [], start
    while cursor <= end:
        chunk_end = min(date(cursor.year, 12, 31), end)
        chunks.append((cursor, chunk_end))
        cursor = date(cursor.year + 1, 1, 1)
    return chunks


def download_open_meteo(
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    timezone: str = "auto",
    model: str = "era5",
) -> pd.DataFrame:
    """Hourly weather, irradiance and particulate matter for one site.

    ``model`` selects the archive model (default ``era5``; see the module
    docstring for why not Open-Meteo's best match). Timestamps are local
    standard time of ``timezone``. Use a zone without
    daylight-saving time, or the timestamps will jump twice a year.
    """
    frames = []
    for chunk_start, chunk_end in _year_chunks(start, end):
        common = {
            "latitude": f"{latitude}",
            "longitude": f"{longitude}",
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "timezone": timezone,
            "wind_speed_unit": "ms",
        }
        logger.info("downloading %s .. %s", chunk_start, chunk_end)
        weather = _fetch(ARCHIVE_URL, WEATHER_VARIABLES, common, models=model)
        air = _fetch(AIR_QUALITY_URL, AIR_QUALITY_VARIABLES, common)
        frames.append(weather.join(air, how="left"))

    data = pd.concat(frames).sort_index()
    data = data[~data.index.duplicated(keep="first")]
    ts = data.index
    out = pd.DataFrame(
        {
            "year": ts.year,
            "month": ts.month,
            "day": ts.day,
            "hour": ts.hour,
            "minute": ts.minute,
        }
    )
    for column in data.columns:
        out[column] = data[column].to_numpy()
    missing = out.drop(columns=["year", "month", "day", "hour", "minute"]).isna().mean()
    missing = missing[missing > 0.05]
    if not missing.empty:
        logger.warning("columns with >5%% missing values: %s", missing.round(3).to_dict())

    site = Location(latitude, longitude, frames[0].attrs.get("utc_offset_hours", 0.0))
    offset = solar_noon_offset_minutes(pd.Series(ts), out[GHI_COLUMN].to_numpy(), site)
    if offset is not None:
        if abs(offset) > MAX_NOON_OFFSET_MINUTES:
            logger.warning(
                "irradiance peaks %+.0f min from computed solar noon: its timestamps may "
                "not match the weather variables",
                offset,
            )
        else:
            logger.info("irradiance is aligned with solar noon (%+.1f min)", offset)
    return out
