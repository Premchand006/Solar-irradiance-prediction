from __future__ import annotations

import pytest

from solar_irradiance.data import load_dataset
from solar_irradiance.location import infer_location
from solar_irradiance.synthetic import make_synthetic_dataset


@pytest.mark.parametrize(
    ("lat", "lon", "utc_offset"),
    [(20.0, 78.0, 5.5), (-33.9, 18.4, 2.0), (51.5, -0.1, 0.0)],
)
def test_location_is_recovered_from_irradiance(tmp_path, lat, lon, utc_offset):
    df = make_synthetic_dataset(
        "2020-01-01", 365, latitude=lat, longitude=lon, utc_offset=utc_offset, seed=3
    )
    path = tmp_path / "year.csv"
    df.to_csv(path, index=False)
    estimate = infer_location(load_dataset(path))
    assert estimate is not None
    assert estimate.location.latitude == pytest.approx(lat, abs=1.0)
    # only solar time is identifiable: apparent longitude = lon - 15 * utc_offset
    assert estimate.location.longitude == pytest.approx(lon - 15 * utc_offset, abs=0.75)


def test_location_from_hourly_samples(tmp_path):
    df = make_synthetic_dataset(
        "2020-01-01", 365, latitude=40.0, longitude=-105.0, utc_offset=-7.0, seed=3
    )
    path = tmp_path / "hourly.csv"
    df.iloc[::4].to_csv(path, index=False)
    estimate = infer_location(load_dataset(path))
    assert estimate is not None
    assert estimate.location.latitude == pytest.approx(40.0, abs=1.5)
    assert estimate.location.longitude == pytest.approx(0.0, abs=0.75)


def test_too_little_data_returns_none(tmp_path):
    path = tmp_path / "short.csv"
    make_synthetic_dataset("2020-01-01", 10).to_csv(path, index=False)
    assert infer_location(load_dataset(path)) is None
