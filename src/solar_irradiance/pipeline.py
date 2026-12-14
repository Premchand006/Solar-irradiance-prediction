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
from solar_irradiance.features import align_features, build_features
from solar_irradiance.location import infer_location
from solar_irradiance.model import (
    ClimatologyBaseline,
    clear_sky_index_target,
    fit_final_model,
    linear_baseline,
    make_xgb,
    predict_ghi,
    tune_hyperparameters,
)
from solar_irradiance.solar import clear_sky_ghi, cos_solar_zenith

logger = logging.getLogger(__name__)

MODEL_FILE = "model.json"
METADATA_FILE = "metadata.json"
SHAP_SAMPLE_ROWS = 20_000


def _solar_geometry(
    df: pd.DataFrame, location: Location | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """cos(zenith) and clear-sky GHI for each row, or (None, None) without a location."""
    if location is None or TIMESTAMP not in df.columns:
        return None, None
    cosz = cos_solar_zenith(
        df[TIMESTAMP], location.latitude, location.longitude, location.utc_offset
    )
    return cosz, clear_sky_ghi(cosz)


def _resolve_target(requested: str, clear_sky: np.ndarray | None) -> str:
    if requested == "auto":
        return "clear_sky_index" if clear_sky is not None else "ghi"
    if requested == "clear_sky_index" and clear_sky is None:
        raise ValueError(
            "target 'clear_sky_index' needs solar geometry (a known or inferred "
            "location and timestamps)"
        )
    return requested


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
                "latitude_method": estimate.latitude_method,
                "closure_cos_zenith_rmse": (
                    round(estimate.closure_rmse, 4) if estimate.closure_rmse is not None else None
                ),
                "daylength_fit_rmse_minutes": round(estimate.daylength_rmse_minutes, 2),
                "daylight_elevation_threshold_deg": estimate.elevation_threshold_deg,
                "n_days": estimate.n_days,
                "solar_noon_spread_minutes": round(estimate.noon_spread_minutes, 2),
                "note": "longitude is apparent (UTC offset 0); "
                "true longitude = apparent + 15 x time-zone offset",
            }

    exclude = tuple(config.exclude_features)
    X_train = build_features(train_df, config.feature_set, location, exclude)
    feature_names = X_train.columns.tolist()
    X_test = align_features(
        feature_names, build_features(test_df, config.feature_set, location, exclude)
    )
    y_train, y_test = train_df[TARGET], test_df[TARGET]
    logger.info("features (%d): %s", len(feature_names), feature_names)

    _, cs_train = _solar_geometry(train_df, location)
    cosz_test, cs_test = _solar_geometry(test_df, location)
    target = _resolve_target(config.target, cs_train)
    if target == "clear_sky_index":
        fit_y, fit_w = clear_sky_index_target(y_train.to_numpy(float), cs_train)
        fit_y = pd.Series(fit_y)
    else:
        fit_y, fit_w = y_train, None
    logger.info("target: %s", target)

    # 1. Hyperparameters
    search_summary: dict[str, Any] | None = None
    if config.search.enabled:
        result = tune_hyperparameters(
            X_train,
            fit_y,
            n_iter=config.search.n_iter,
            n_splits=config.search.n_splits,
            max_rows=config.search.max_rows,
            n_jobs=config.search.n_jobs,
            random_state=config.random_state,
            sample_weight=fit_w,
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
        fit_y,
        params,
        validation_fraction=config.validation_fraction,
        early_stopping_rounds=config.early_stopping_rounds,
        max_estimators=config.max_estimators,
        random_state=config.random_state,
        sample_weight=fit_w,
    )
    y_pred = predict_ghi(fit.model, X_test, cs_test if target == "clear_sky_index" else None)

    # 3. Baselines
    y_true = y_test.to_numpy(float)
    day = daytime_mask(y_true, cosz_test)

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

    shap_rows = np.random.default_rng(0).permutation(len(X_test))[:SHAP_SAMPLE_ROWS]
    shap_values = plots.shap_importance(
        fit.model,
        X_test.iloc[shap_rows],
        cs_test[shap_rows] if target == "clear_sky_index" else None,
    )

    # 4. Persist
    fit.model.save_model(out_dir / MODEL_FILE)
    metadata = {
        "features": feature_names,
        "feature_set": config.feature_set,
        "exclude_features": list(exclude),
        "target": target,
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
        "daytime_definition": "cos_zenith > 0" if cosz_test is not None else "measured GHI > 0",
        "search": search_summary,
        "model": {
            k: metadata[k] for k in ("target", "params", "best_iteration", "validation_rmse")
        },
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
        if config.learning_curve and target == "ghi":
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

    exclude = tuple(meta.get("exclude_features", ()))
    X = align_features(meta["features"], build_features(df, meta["feature_set"], location, exclude))
    _, clear_sky = _solar_geometry(df, location)
    use_cs = meta.get("target", "ghi") == "clear_sky_index"
    out = pd.DataFrame({"predicted_ghi": predict_ghi(model, X, clear_sky if use_cs else None)})
    if TIMESTAMP in df.columns:
        out.insert(0, TIMESTAMP, df[TIMESTAMP].to_numpy())
    if TARGET in df.columns:
        out["measured_ghi"] = df[TARGET].to_numpy()
    return out
