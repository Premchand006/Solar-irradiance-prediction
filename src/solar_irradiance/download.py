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

Timing. Every variable is requested in UTC, where each value belongs to an
exact UTC hour, and timestamps are then converted to the site's local
*standard* time (no daylight saving). In a half-hour time zone such as IST
(UTC+5:30), the local timestamps therefore fall at half past the hour.
Requesting the local zone from Open-Meteo instead would label every value
30 minutes earlier than the moment it describes. Irradiance uses the
``*_instant`` variables, which refer to the same moment as the weather
variables. The plain irradiance variables are means over the preceding hour
and peak about 30 minutes after solar noon. After every download,
``solar_noon_offset_minutes`` measures the alignment, and a warning is logged
if it is off by more than ``MAX_NOON_OFFSET_MINUTES``.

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
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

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
    "shortwave_radiation_instant": GHI_COLUMN,
    "direct_normal_irradiance_instant": "DirectNormalIrradiance(DNI)(W/m²)",
    "diffuse_radiation_instant": "DiffuseHorizontalIrradiance(DIF)(W/m²)",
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
    return frame


def standard_utc_offset_hours(timezone: str, year: int) -> float:
    """UTC offset of an IANA ``timezone`` without daylight saving, in hours."""
    moment = datetime(year, 1, 15, 12, tzinfo=ZoneInfo(timezone))
    return (moment.utcoffset() - moment.dst()).total_seconds() / 3600.0


def _resolve_timezone(latitude: float, longitude: float, timezone: str, model: str) -> str:
    """IANA zone name; ``auto`` asks Open-Meteo for the site's zone."""
    if timezone != "auto":
        return timezone
    payload = _get_json(
        ARCHIVE_URL,
        {
            "latitude": f"{latitude}",
            "longitude": f"{longitude}",
            "start_date": "2020-01-01",
            "end_date": "2020-01-01",
            "hourly": "temperature_2m",
            "timezone": "auto",
            "models": model,
        },
    )
    return payload["timezone"]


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
    docstring for why not Open-Meteo's best match). Data are fetched in UTC and
    timestamped in the local *standard* time of ``timezone`` (daylight saving
    is ignored), covering local dates ``start`` to ``end``.
    """
    zone = _resolve_timezone(latitude, longitude, timezone, model)
    utc_offset = standard_utc_offset_hours(zone, start.year)
    logger.info("local standard time of %s is UTC%+g", zone, utc_offset)

    # local dates span parts of the neighbouring UTC dates
    one_day = timedelta(days=1)
    frames = []
    for chunk_start, chunk_end in _year_chunks(start - one_day, end + one_day):
        common = {
            "latitude": f"{latitude}",
            "longitude": f"{longitude}",
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        }
        logger.info("downloading %s .. %s (UTC)", chunk_start, chunk_end)
        weather = _fetch(ARCHIVE_URL, WEATHER_VARIABLES, common, models=model)
        air = _fetch(AIR_QUALITY_URL, AIR_QUALITY_VARIABLES, common)
        frames.append(weather.join(air, how="left"))

    data = pd.concat(frames).sort_index()
    data = data[~data.index.duplicated(keep="first")]
    data.index = data.index + pd.Timedelta(hours=utc_offset)
    in_range = (data.index >= pd.Timestamp(start)) & (data.index < pd.Timestamp(end + one_day))
    data = data[in_range]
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

    site = Location(latitude, longitude, utc_offset)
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
