"""Regression metrics for irradiance forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

IRRADIANCE_BINS: tuple[float, ...] = (0, 10, 50, 150, 300, 600, 1000, np.inf)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R², mean bias error and RMSE normalised by the mean observation."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"n": 0}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mean_obs = float(y_true.mean())
    return {
        "n": len(y_true),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "mbe": float(np.mean(y_pred - y_true)),
        "nrmse_mean": rmse / mean_obs if mean_obs else float("nan"),
    }


def skill_score(rmse_model: float, rmse_reference: float) -> float:
    """Forecast skill relative to a reference: 1 - RMSE_model / RMSE_reference."""
    return 1.0 - rmse_model / rmse_reference if rmse_reference else float("nan")


def daytime_mask(y_true: np.ndarray, cos_zenith: np.ndarray | None = None) -> np.ndarray:
    """Daytime rows: sun above the horizon if geometry is known, else measured GHI > 0.

    Night rows are trivially ~0 and inflate R², so daytime metrics are the
    meaningful ones for solar forecasting.
    """
    if cos_zenith is not None:
        return np.asarray(cos_zenith) > 0
    return np.asarray(y_true) > 0


def metrics_by_range(
    y_true: np.ndarray, y_pred: np.ndarray, bins: tuple[float, ...] = IRRADIANCE_BINS
) -> pd.DataFrame:
    """Error statistics within bins of *measured* irradiance."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    labels = pd.cut(y_true, bins=list(bins), right=False)
    frame = pd.DataFrame({"bin": labels, "err": y_pred - y_true})
    grouped = frame.groupby("bin", observed=True)["err"]
    out = pd.DataFrame(
        {
            "n": grouped.size(),
            "rmse": grouped.apply(lambda e: float(np.sqrt(np.mean(e**2)))),
            "mae": grouped.apply(lambda e: float(np.mean(np.abs(e)))),
            "mbe": grouped.mean(),
        }
    )
    out.index = out.index.astype(str)
    out.index.name = "measured_ghi_w_m2"
    return out
