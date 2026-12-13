from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solar_irradiance.evaluation import (
    daytime_mask,
    metrics_by_range,
    regression_metrics,
    skill_score,
)
from solar_irradiance.model import ClimatologyBaseline, clear_sky_index_target, weighted_rmse


def test_regression_metrics_known_values():
    m = regression_metrics(np.array([0.0, 10.0, 20.0]), np.array([0.0, 13.0, 16.0]))
    assert m["n"] == 3
    assert m["rmse"] == pytest.approx(np.sqrt((9 + 16) / 3))
    assert m["mae"] == pytest.approx(7 / 3)
    assert m["mbe"] == pytest.approx(-1 / 3)


def test_skill_score():
    assert skill_score(50.0, 100.0) == pytest.approx(0.5)


def test_daytime_mask_prefers_geometry():
    y = np.array([0.0, 5.0, 0.0])
    assert daytime_mask(y).tolist() == [False, True, False]
    assert daytime_mask(y, np.array([0.1, 0.2, 0.3])).tolist() == [True, True, True]


def test_metrics_by_range_bins_on_measured_value():
    y = np.array([0.0, 5.0, 100.0, 700.0])
    out = metrics_by_range(y, y + 10)
    assert out["n"].sum() == 4
    assert np.allclose(out["mbe"], 10.0)


def test_climatology_baseline_uses_slot_means_and_fallback():
    df = pd.DataFrame({"month": [1, 1, 1], "hour": [12, 12, 0]})
    y = pd.Series([400.0, 600.0, 0.0])
    model = ClimatologyBaseline().fit(df, y)
    pred = model.predict(pd.DataFrame({"month": [1, 2], "hour": [12, 12]}))
    assert pred[0] == pytest.approx(500.0)
    assert pred[1] == pytest.approx(y.mean())  # unseen slot


def test_clear_sky_index_weighting_equals_ghi_error():
    rng = np.random.default_rng(0)
    cs = rng.uniform(50, 1000, 500)
    ghi = cs * rng.uniform(0.2, 1.0, 500)
    k, w = clear_sky_index_target(ghi, cs)
    k_pred = k + rng.normal(0, 0.05, 500)
    ghi_rmse = np.sqrt(np.mean((k_pred * cs - ghi) ** 2))
    assert weighted_rmse(k_pred - k, w) == pytest.approx(ghi_rmse)


def test_clear_sky_index_is_zero_below_floor():
    k, _ = clear_sky_index_target(np.array([5.0, 500.0]), np.array([10.0, 1000.0]))
    assert k.tolist() == [0.0, 0.5]
