from __future__ import annotations

import pytest

from solar_irradiance.config import Location
from solar_irradiance.data import TARGET, TIMESTAMP, load_dataset
from solar_irradiance.location import infer_location, solar_noon_offset_minutes
from solar_irradiance.synthetic import make_synthetic_dataset


def _load(tmp_path, df, drop_beam=False):
    if drop_beam:
        df = df.drop(columns=[c for c in df.columns if c.startswith(("Direct", "Diffuse"))])
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return load_dataset(path)


@pytest.mark.parametrize(
    ("lat", "lon", "utc_offset"),
    [(20.0, 78.0, 5.5), (27.54, 71.92, 5.5), (-33.9, 18.4, 2.0), (51.5, -0.1, 0.0)],
)
def test_latitude_from_beam_diffuse_closure(tmp_path, lat, lon, utc_offset):
    df = make_synthetic_dataset(
        "2020-01-01", 365, latitude=lat, longitude=lon, utc_offset=utc_offset, seed=3
    )
    estimate = infer_location(_load(tmp_path, df.iloc[::4]))  # hourly samples
    assert estimate is not None
    assert estimate.latitude_method == "closure"
    assert estimate.location.latitude == pytest.approx(lat, abs=0.1)
    # only solar time is identifiable: apparent longitude = lon - 15 * utc_offset
    assert estimate.location.longitude == pytest.approx(lon - 15 * utc_offset, abs=0.75)


@pytest.mark.parametrize(("lat", "step"), [(20.0, 1), (-33.9, 1), (40.0, 4)])
def test_latitude_falls_back_to_day_length_without_dni_dhi(tmp_path, lat, step):
    df = make_synthetic_dataset(
        "2020-01-01", 365, latitude=lat, longitude=10.0, utc_offset=0.0, seed=3
    )
    estimate = infer_location(_load(tmp_path, df.iloc[::step], drop_beam=True))
    assert estimate is not None
    assert estimate.latitude_method == "day length"
    assert estimate.location.latitude == pytest.approx(lat, abs=1.5)
    assert estimate.location.longitude == pytest.approx(10.0, abs=0.75)


@pytest.mark.parametrize("shift_steps", [0, -2, 4])
def test_solar_noon_offset_measures_misaligned_irradiance(tmp_path, shift_steps):
    site = Location(27.5, 71.9, 5.5)
    df = make_synthetic_dataset(
        "2021-03-01", 60, latitude=site.latitude, longitude=site.longitude, utc_offset=5.5, seed=2
    )
    path = tmp_path / "site.csv"
    df.to_csv(path, index=False)
    data = load_dataset(path)
    # move GHI by whole 15-minute steps: negative = it peaks early
    ghi = data[TARGET].shift(shift_steps).fillna(0.0).to_numpy()
    offset = solar_noon_offset_minutes(data[TIMESTAMP], ghi, site)
    assert offset == pytest.approx(15 * shift_steps, abs=3.0)


def test_too_little_data_returns_none(tmp_path):
    path = tmp_path / "short.csv"
    make_synthetic_dataset("2020-01-01", 10).to_csv(path, index=False)
    assert infer_location(load_dataset(path)) is None
