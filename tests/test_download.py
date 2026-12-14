from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import pytest

from solar_irradiance import download
from solar_irradiance.data import TARGET, normalise_columns
from solar_irradiance.solar import cos_solar_zenith


def _fake_get_json(url: str, params: dict[str, str], retries: int = 4) -> dict:
    """Every variable's value is the UTC hour of day it belongs to."""
    times = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
    for var in params["hourly"].split(","):
        hourly[var] = [float(t.hour) for t in times]
    return {"hourly": hourly, "timezone": "Asia/Kolkata"}


def test_download_builds_original_schema_across_year_boundary(monkeypatch):
    monkeypatch.setattr(download, "_get_json", _fake_get_json)
    out = download.download_open_meteo(27.5, 71.9, date(2023, 12, 31), date(2024, 1, 1))
    assert len(out) == 48
    assert out[["year", "month", "day"]].iloc[[0, -1]].values.tolist() == [
        [2023, 12, 31],
        [2024, 1, 1],
    ]
    cleaned = normalise_columns(out)
    assert TARGET in cleaned.columns
    assert {"particulate_matter2_5", "wind_speed100m", "liquid_precipitation"} <= set(
        cleaned.columns
    )


def test_timestamps_are_local_standard_time_of_utc_values(monkeypatch):
    monkeypatch.setattr(download, "_get_json", _fake_get_json)
    out = download.download_open_meteo(
        27.5, 71.9, date(2024, 1, 1), date(2024, 1, 1), timezone="Asia/Kolkata"
    )
    # IST is UTC+5:30: each UTC hour lands at half past a local hour
    assert set(out["minute"]) == {30}
    local_hours = out["hour"] + out["minute"] / 60
    assert ((local_hours - 5.5) % 24 == out[download.GHI_COLUMN]).all()


@pytest.mark.parametrize(
    ("zone", "hours"),
    [("Asia/Kolkata", 5.5), ("Australia/Adelaide", 9.5), ("America/Denver", -7.0), ("GMT", 0.0)],
)
def test_standard_utc_offset_ignores_daylight_saving(zone, hours):
    for year in (2023, 2026):
        assert download.standard_utc_offset_hours(zone, year) == hours


def test_requests_are_utc_era5_and_instant_irradiance(monkeypatch):
    seen: list[tuple[str, dict[str, str]]] = []

    def recording(url, params, retries=4):
        seen.append((url, params))
        return _fake_get_json(url, params, retries)

    monkeypatch.setattr(download, "_get_json", recording)
    download.download_open_meteo(27.5, 71.9, date(2024, 1, 1), date(2024, 1, 1))
    archive = [p for u, p in seen if u == download.ARCHIVE_URL]
    air = [p for u, p in seen if u == download.AIR_QUALITY_URL]
    assert archive and all(p["models"] == "era5" for p in archive)
    assert air and all("models" not in p for p in air)
    data = [p for p in archive + air if p["timezone"] != "auto"]
    assert data and all(p["timezone"] == "GMT" for p in data)
    # instant irradiance refers to the same moment as the weather variables
    assert all("shortwave_radiation_instant" in p["hourly"] for p in archive if p in data)


def _clear_sky_get_json(shift_minutes: float):
    """Fake archive whose GHI follows the sun at the site, displaced in time."""

    def fake(url: str, params: dict[str, str], retries: int = 4) -> dict:
        payload = _fake_get_json(url, params, retries)
        times = pd.DatetimeIndex(payload["hourly"]["time"])  # UTC
        cosz = cos_solar_zenith(
            times - pd.Timedelta(minutes=shift_minutes),
            float(params["latitude"]),
            float(params["longitude"]),
        )
        if "shortwave_radiation_instant" in params["hourly"]:
            payload["hourly"]["shortwave_radiation_instant"] = (1000 * cosz.clip(0)).tolist()
        return payload

    return fake


@pytest.mark.parametrize(("shift", "warned"), [(0, False), (-25, True), (30, True)])
def test_download_warns_when_irradiance_is_off_solar_noon(monkeypatch, caplog, shift, warned):
    monkeypatch.setattr(download, "_get_json", _clear_sky_get_json(shift))
    with caplog.at_level(logging.INFO, logger=download.__name__):
        download.download_open_meteo(
            27.54, 71.92, date(2024, 3, 1), date(2024, 3, 21), timezone="Asia/Kolkata"
        )
    assert ("solar noon:" in caplog.text) is warned
    assert ("aligned with solar noon" in caplog.text) is not warned
