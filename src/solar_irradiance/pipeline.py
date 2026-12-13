"""End-to-end training/evaluation pipeline and model persistence."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from solar_irradiance import plots
from solar_irradiance.config import DEFAULT_XGB_PARAMS, Location, PipelineConfig
from solar_irradiance.data import TARGET, TIMESTAMP, load_dataset
from solar_irradiance.evaluation import (
    daytime_mask,
    metrics_by_range,
    regression_metrics,
    skill_score,
)
from solar_irradiance.features import COS_ZENITH, align_features, build_features
from solar_irradiance.location import infer_location
from solar_irradiance.model import (
    ClimatologyBaseline,
    fit_final_model,
    linear_baseline,
    make_xgb,
    predict_ghi,
    tune_hyperparameters,
)

logger = logging.getLogger(__name__)

MODEL_FILE = "model.json"
METADATA_FILE = "metadata.json"
SHAP_SAMPLE_ROWS = 20_000


def _evaluate(y: np.ndarray, pred: np.ndarray, day: np.ndarray) -> dict[str, Any]:
    return {"all": regression_metrics(y, pred), "daytime": regression_metrics(y[day], pred[day])}


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Train on ``config.train_path``, evaluate on ``config.test_path`` and write artifacts.

    Artifacts in ``config.output_dir``: ``model.json``, ``metadata.json``,
    ``metrics.json``, ``metrics_by_range.csv``, ``predictions.csv`` and
    ``figures/*.png``.
    """
    started = time.perf_counter()
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_dataset(config.train_path, config.max_interpolation_gap)
    test_df = load_dataset(config.test_path, config.max_interpolation_gap)

    # Solar-geometry features: use given coordinates, or infer them from training GHI
    location = config.location
    location_info: dict[str, Any] | None = (
        {"source": "given", **asdict(location)} if location else None
    )
    if location is None and config.infer_location and config.feature_set == "engineered":
        estimate = infer_location(train_df)
        if estimate is not None:
            location = estimate.location
            location_info = {
                "source": "inferred",
                **asdict(location),
                "daylength_fit_rmse_minutes": round(estimate.daylength_rmse_minutes, 2),
                "daylight_elevation_threshold_deg": estimate.elevation_threshold_deg,
                "n_days": estimate.n_days,
                "solar_noon_spread_minutes": round(estimate.noon_spread_minutes, 2),
                "note": "longitude is apparent (UTC offset 0); "
                "true longitude = apparent + 15 x time-zone offset",
            }

    X_train = build_features(train_df, config.feature_set, location)
    feature_names = X_train.columns.tolist()
    X_test = align_features(feature_names, build_features(test_df, config.feature_set, location))
    y_train, y_test = train_df[TARGET], test_df[TARGET]
    logger.info("features (%d): %s", len(feature_names), feature_names)

    # 1. Hyperparameters
    search_summary: dict[str, Any] | None = None
    if config.search.enabled:
        result = tune_hyperparameters(
            X_train,
            y_train,
            n_iter=config.search.n_iter,
            n_splits=config.search.n_splits,
            max_rows=config.search.max_rows,
            n_jobs=config.search.n_jobs,
            random_state=config.random_state,
        )
        params = result.best_params
        search_summary = asdict(result)
        logger.info(
            "best params: %s (CV RMSE %.3f +/- %.3f)",
            params,
            result.best_cv_rmse,
            result.cv_rmse_std,
        )
    else:
        params = dict(DEFAULT_XGB_PARAMS)

    # 2. Final model: early stopping on the latest training slice, refit on all training data
    fit = fit_final_model(
        X_train,
        y_train,
        params,
        validation_fraction=config.validation_fraction,
        early_stopping_rounds=config.early_stopping_rounds,
        max_estimators=config.max_estimators,
        random_state=config.random_state,
    )
    y_pred = predict_ghi(fit.model, X_test)

    # 3. Baselines
    y_true = y_test.to_numpy(float)
    cosz = X_test[COS_ZENITH].to_numpy() if COS_ZENITH in X_test.columns else None
    day = daytime_mask(y_true, cosz)

    baselines: dict[str, np.ndarray] = {
        "linear_regression": np.clip(
            linear_baseline().fit(X_train, y_train).predict(X_test), 0.0, None
        )
    }
    try:
        baselines["climatology"] = ClimatologyBaseline().fit(train_df, y_train).predict(test_df)
    except ValueError as exc:
        logger.warning("climatology baseline skipped: %s", exc)

    metrics: dict[str, Any] = {"xgboost": _evaluate(y_true, y_pred, day)}
    for name, pred in baselines.items():
        metrics[name] = _evaluate(y_true, pred, day)
    if "climatology" in metrics:
        ref = metrics["climatology"]
        metrics["skill_vs_climatology"] = {
            scope: skill_score(metrics["xgboost"][scope]["rmse"], ref[scope]["rmse"])
            for scope in ("all", "daytime")
        }

    by_range = metrics_by_range(y_true, y_pred)
    by_range.to_csv(out_dir / "metrics_by_range.csv")

    shap_values = plots.shap_importance(
        fit.model, X_test.sample(min(SHAP_SAMPLE_ROWS, len(X_test)), random_state=0)
    )

    # 4. Persist
    fit.model.save_model(out_dir / MODEL_FILE)
    metadata = {
        "features": feature_names,
        "feature_set": config.feature_set,
        "location": asdict(location) if location else None,
        "params": fit.params,
        "best_iteration": fit.best_iteration,
        "validation_rmse": fit.validation_rmse,
        "xgboost_version": xgb.__version__,
    }
    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    predictions = pd.DataFrame({"measured_ghi": y_true, "predicted_ghi": y_pred})
    if TIMESTAMP in test_df.columns:
        predictions.insert(0, TIMESTAMP, test_df[TIMESTAMP].to_numpy())
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    summary = {
        "config": config.to_dict(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_daytime_test": int(day.sum()),
        "location": location_info,
        "daytime_definition": "cos_zenith > 0" if cosz is not None else "measured GHI > 0",
        "search": search_summary,
        "model": {k: metadata[k] for k in ("params", "best_iteration", "validation_rmse")},
        "metrics": metrics,
        "shap_mean_abs": shap_values.round(4).to_dict(),
    }

    if config.make_plots:
        fig_dir = out_dir / "figures"
        plots.plot_feature_importance(fit.model, shap_values, fig_dir / "feature_importance.png")
        plots.plot_prediction_diagnostics(y_true, y_pred, fig_dir / "prediction_diagnostics.png")
        if TIMESTAMP in test_df.columns:
            plots.plot_time_series(
                test_df[TIMESTAMP], y_true, y_pred, fig_dir / "test_time_series.png"
            )
        if config.learning_curve:
            lc_model = make_xgb(random_state=config.random_state, **fit.params)
            plots.plot_learning_curve(lc_model, X_train, y_train, fig_dir / "learning_curve.png")

    summary["runtime_seconds"] = round(time.perf_counter() - started, 1)
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    return summary


def load_model(model_dir: str | Path) -> tuple[xgb.XGBRegressor, dict[str, Any]]:
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    model = xgb.XGBRegressor()
    model.load_model(model_dir / MODEL_FILE)
    return model, metadata


def predict_file(
    model_dir: str | Path, data_path: str | Path, max_interpolation_gap: int = 4
) -> pd.DataFrame:
    """Predict GHI for a CSV with the same schema as the training data.

    A target column is optional; when present it is included for comparison.
    """
    model, meta = load_model(model_dir)
    location = Location(**meta["location"]) if meta.get("location") else None
    df = load_dataset(data_path, max_interpolation_gap, require_target=False)

    X = align_features(meta["features"], build_features(df, meta["feature_set"], location))
    out = pd.DataFrame({"predicted_ghi": predict_ghi(model, X)})
    if TIMESTAMP in df.columns:
        out.insert(0, TIMESTAMP, df[TIMESTAMP].to_numpy())
    if TARGET in df.columns:
        out["measured_ghi"] = df[TARGET].to_numpy()
    return out
