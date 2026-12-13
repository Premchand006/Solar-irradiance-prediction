from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solar_irradiance.config import Location
from solar_irradiance.data import LEAKY_COLUMNS, TARGET, load_dataset
from solar_irradiance.features import (
    CLEAR_SKY,
    COS_ZENITH,
    align_features,
    build_features,
    trailing_weather_features,
)
from solar_irradiance.solar import clear_sky_ghi, cos_solar_zenith


def test_sun_overhead_at_equator_equinox_noon():
    # 0° longitude, UTC: solar noon is ~12:07 on 20 March (equation of time).
    cosz = cos_solar_zenith(pd.to_datetime(["2023-03-20 12:07"]), 0.0, 0.0, 0.0)
    assert cosz[0] == pytest.approx(1.0, abs=2e-3)


def test_sun_below_horizon_at_midnight():
    cosz = cos_solar_zenith(pd.to_datetime(["2023-06-21 00:00"]), 20.0, 78.0, 5.5)
    assert cosz[0] < 0
    assert clear_sky_ghi(cosz)[0] == 0.0


def test_clear_sky_is_bounded():
    ghi = clear_sky_ghi(np.linspace(-1, 1, 101))
    assert ghi.min() == 0.0
    assert ghi.max() < 1098.0


@pytest.fixture
def train_df(synthetic_csvs):
    return load_dataset(synthetic_csvs[0])


def test_leaky_and_target_columns_never_reach_the_model(train_df):
    for feature_set in ("original", "engineered"):
        X = build_features(train_df, feature_set)
        assert TARGET not in X.columns
        assert not set(LEAKY_COLUMNS) & set(X.columns)


def test_original_feature_set_matches_notebook_selection(train_df):
    X = build_features(train_df, "original")
    assert "minute" not in X.columns
    assert "month" not in X.columns
    assert "hour" in X.columns


def test_solar_geometry_replaces_season_identifiers(train_df):
    X = build_features(train_df, "engineered", Location(20.0, 78.0, 5.5))
    for col in ("time_of_day_sin", COS_ZENITH, CLEAR_SKY, "temp_range_24h"):
        assert col in X.columns
    for col in ("year", "month", "day_of_year_sin", "day_of_year_cos"):
        assert col not in X.columns
    assert (X.dtypes == "float32").all()


def test_without_location_day_of_year_is_kept(train_df):
    X = build_features(train_df, "engineered")
    assert {"day_of_year_sin", "day_of_year_cos"} <= set(X.columns)
    assert COS_ZENITH not in X.columns


def test_exclude_removes_named_features(train_df):
    X = build_features(train_df, "engineered", exclude=("particulate_matter10",))
    assert "particulate_matter10" not in X.columns


def test_trailing_features_never_look_ahead(train_df):
    """Changing the future must not change any feature of the past."""
    cut = len(train_df) // 2
    future_changed = train_df.copy()
    future_changed.loc[cut:, "ambient_temperature"] += 25.0
    future_changed.loc[cut:, "relative_humidity"] -= 20.0
    a = trailing_weather_features(train_df).iloc[:cut]
    b = trailing_weather_features(future_changed).iloc[:cut]
    pd.testing.assert_frame_equal(a, b)


def test_trailing_temperature_change_matches_lag(train_df):
    out = trailing_weather_features(train_df)
    temp = train_df["ambient_temperature"].to_numpy()
    # 15-minute data: one hour is four rows back
    np.testing.assert_allclose(
        out["temp_change_1h"].to_numpy()[4:], temp[4:] - temp[:-4], rtol=1e-5
    )
    assert np.isnan(out["temp_change_1h"].iloc[0])


def test_feature_order_is_deterministic(train_df):
    a = build_features(train_df).columns.tolist()
    b = build_features(train_df.copy()).columns.tolist()
    assert a == b


def test_align_features_reorders_and_fills_missing():
    X = pd.DataFrame({"b": [1.0], "c": [2.0]})
    out = align_features(["a", "b"], X)
    assert out.columns.tolist() == ["a", "b"]
    assert np.isnan(out.loc[0, "a"])
