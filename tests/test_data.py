from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solar_irradiance.data import TARGET, TIMESTAMP, load_dataset, to_snake_case


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("GlobalHorizontalIrradiance(GHI)(W/m²)", "global_horizontal_irradiance"),
        ("GlobalHorizontalIrradiance(GHI)(W/m�)", "global_horizontal_irradiance"),
        ("DirectNormalIrradiance(DNI)(W/m²)", "direct_normal_irradiance"),
        ("ParticulateMatter2.5(µg/m³)", "particulate_matter2_5"),
        ("WindSpeed100m(m/s)", "wind_speed100m"),
        ("RelativeHumidity(%)", "relative_humidity"),
        ("hour", "hour"),
    ],
)
def test_to_snake_case_strips_units_and_survives_mangled_encoding(raw, expected):
    assert to_snake_case(raw) == expected


def _write(df: pd.DataFrame, path, encoding="utf-8"):
    df.to_csv(path, index=False, encoding=encoding)
    return path


def test_load_reads_cp1252_and_sorts_chronologically(tmp_path):
    df = pd.DataFrame(
        {
            "year": [2020, 2020, 2020],
            "month": [1, 1, 1],
            "day": [1, 1, 1],
            "hour": [12, 10, 11],
            "minute": [0, 0, 0],
            "GlobalHorizontalIrradiance(GHI)(W/m²)": [600.0, 400.0, 500.0],
            "AmbientTemperature(°C)": [30.0, 20.0, 25.0],
        }
    )
    out = load_dataset(_write(df, tmp_path / "x.csv", encoding="cp1252"))
    assert out[TIMESTAMP].is_monotonic_increasing
    assert out[TARGET].tolist() == [400.0, 500.0, 600.0]


def test_missing_target_rows_are_dropped_not_imputed(tmp_path):
    df = pd.DataFrame(
        {
            "hour": [8, 9, 10, 11],
            "GlobalHorizontalIrradiance(GHI)(W/m²)": [100.0, np.nan, 300.0, 400.0],
            "RelativeHumidity(%)": [50.0, np.nan, 70.0, 80.0],
        }
    )
    out = load_dataset(_write(df, tmp_path / "x.csv"))
    assert len(out) == 3
    assert not out[TARGET].isna().any()


def test_feature_interpolation_respects_gap_limit(tmp_path):
    humidity = [10.0, np.nan, 30.0, np.nan, np.nan, np.nan, 70.0]
    df = pd.DataFrame(
        {
            "hour": range(7),
            "GlobalHorizontalIrradiance(GHI)(W/m²)": [1.0] * 7,
            "RelativeHumidity(%)": humidity,
        }
    )
    out = load_dataset(_write(df, tmp_path / "x.csv"), max_interpolation_gap=1)
    rh = out["relative_humidity"]
    assert rh[1] == pytest.approx(20.0)
    # only the first missing value of the 3-step gap is filled
    assert rh[3] == pytest.approx(40.0)
    assert rh[4:6].isna().all()


def test_duplicate_timestamps_are_dropped(tmp_path):
    df = pd.DataFrame(
        {
            "year": [2020] * 3,
            "month": [1] * 3,
            "day": [1] * 3,
            "hour": [10, 10, 11],
            "GlobalHorizontalIrradiance(GHI)(W/m²)": [1.0, 2.0, 3.0],
        }
    )
    assert len(load_dataset(_write(df, tmp_path / "x.csv"))) == 2


def test_missing_target_column_raises(tmp_path):
    df = pd.DataFrame({"hour": [1, 2], "RelativeHumidity(%)": [1.0, 2.0]})
    with pytest.raises(KeyError, match="global_horizontal_irradiance"):
        load_dataset(_write(df, tmp_path / "x.csv"))
    assert len(load_dataset(tmp_path / "x.csv", require_target=False)) == 2
