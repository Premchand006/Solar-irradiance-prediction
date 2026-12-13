from __future__ import annotations

from datetime import date

import pandas as pd

from solar_irradiance import download
from solar_irradiance.data import TARGET, normalise_columns


def _fake_get_json(url: str, params: dict[str, str], retries: int = 4) -> dict:
    times = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
    for var in params["hourly"].split(","):
        hourly[var] = [float(i % 24) for i in range(len(times))]
    return {"hourly": hourly}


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


def test_archive_requests_are_pinned_to_era5(monkeypatch):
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
