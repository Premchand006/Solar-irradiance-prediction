"""Model training: chronological hyperparameter search, early stopping, baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

PARAM_DISTRIBUTIONS: dict[str, Any] = {
    "max_depth": randint(4, 11),
    "learning_rate": loguniform(0.02, 0.2),
    "n_estimators": randint(200, 801),
    "min_child_weight": loguniform(1.0, 50.0),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "reg_lambda": loguniform(0.1, 20.0),
    "reg_alpha": loguniform(1e-3, 5.0),
}


def make_xgb(random_state: int = 42, n_jobs: int = -1, **params: Any) -> xgb.XGBRegressor:
    """XGBoost regressor with the histogram tree method (fast on large data)."""
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
        **params,
    )


def _strided(n_rows: int, max_rows: int) -> np.ndarray:
    """Evenly thinned row positions, chronological order preserved."""
    step = max(1, int(np.ceil(n_rows / max_rows)))
    return np.arange(0, n_rows, step)


def weighted_rmse(err: np.ndarray, weight: np.ndarray | None) -> float:
    """sqrt(mean(w * err²)). With w = clear-sky² and a clear-sky-index target
    this is exactly the RMSE of the implied GHI."""
    sq = err**2 if weight is None else weight * err**2
    return float(np.sqrt(np.mean(sq)))


@dataclass
class SearchResult:
    best_params: dict[str, Any]
    best_cv_rmse: float
    cv_rmse_std: float
    n_rows: int


def _cv_candidate(
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    random_state: int,
) -> tuple[float, float]:
    scores = []
    for train_idx, val_idx in splits:
        model = make_xgb(random_state=random_state, n_jobs=1, **params)
        model.fit(
            X.iloc[train_idx], y[train_idx], sample_weight=None if w is None else w[train_idx]
        )
        err = model.predict(X.iloc[val_idx]) - y[val_idx]
        scores.append(weighted_rmse(err, None if w is None else w[val_idx]))
    return float(np.mean(scores)), float(np.std(scores))


def tune_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_iter: int,
    n_splits: int,
    max_rows: int,
    n_jobs: int,
    random_state: int,
    sample_weight: np.ndarray | None = None,
) -> SearchResult:
    """Randomized search scored by (weighted) RMSE on forward-chaining folds.

    Each candidate is fitted single-threaded and candidates run in parallel,
    which avoids the thread oversubscription of nesting two ``n_jobs=-1``.
    """
    rows = _strided(len(X), max_rows)
    X_s = X.iloc[rows]
    y_s = np.asarray(y, dtype=float)[rows]
    w_s = None if sample_weight is None else np.asarray(sample_weight, dtype=float)[rows]
    splits = list(TimeSeriesSplit(n_splits=n_splits).split(X_s))
    candidates = [
        {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        for c in ParameterSampler(PARAM_DISTRIBUTIONS, n_iter, random_state=random_state)
    ]
    logger.info(
        "hyperparameter search: %d candidates x %d folds on %d rows", n_iter, n_splits, len(X_s)
    )
    results = Parallel(n_jobs=n_jobs)(
        delayed(_cv_candidate)(c, X_s, y_s, w_s, splits, random_state) for c in candidates
    )
    best = int(np.argmin([mean for mean, _ in results]))
    return SearchResult(
        best_params=candidates[best],
        best_cv_rmse=results[best][0],
        cv_rmse_std=results[best][1],
        n_rows=len(X_s),
    )


@dataclass
class FitResult:
    model: xgb.XGBRegressor
    params: dict[str, Any]
    best_iteration: int
    validation_rmse: float


def fit_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict[str, Any],
    *,
    validation_fraction: float,
    early_stopping_rounds: int,
    max_estimators: int,
    random_state: int,
    sample_weight: np.ndarray | None = None,
) -> FitResult:
    """Pick the number of trees by early stopping on the most recent slice of
    the training data, then refit on all training rows with that many trees.

    The test set is never used for model selection.
    """
    params = {k: v for k, v in params.items() if k != "n_estimators"}
    y_arr = np.asarray(y, dtype=float)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    split = int(len(X) * (1.0 - validation_fraction))

    probe = make_xgb(
        random_state=random_state,
        n_estimators=max_estimators,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric="rmse",
        **params,
    )
    probe.fit(
        X.iloc[:split],
        y_arr[:split],
        sample_weight=None if w is None else w[:split],
        eval_set=[(X.iloc[split:], y_arr[split:])],
        sample_weight_eval_set=None if w is None else [w[split:]],
        verbose=False,
    )
    best_iteration = int(probe.best_iteration)
    err = probe.predict(X.iloc[split:], iteration_range=(0, best_iteration + 1)) - y_arr[split:]
    validation_rmse = weighted_rmse(err, None if w is None else w[split:])
    logger.info(
        "early stopping: best iteration %d, validation RMSE %.3f", best_iteration, validation_rmse
    )

    final_params = {**params, "n_estimators": best_iteration + 1}
    model = make_xgb(random_state=random_state, **final_params)
    model.fit(X, y_arr, sample_weight=w, verbose=False)
    return FitResult(model, final_params, best_iteration, validation_rmse)


# Below this clear-sky GHI (W/m²) the clear-sky index is ill-defined (sun near
# the horizon); such rows get a near-zero weight anyway.
CLEAR_SKY_FLOOR = 20.0


def clear_sky_index_target(y: np.ndarray, clear_sky: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clear-sky index target k = GHI / GHI_clear and weights GHI_clear².

    With these weights the weighted squared error of k equals the squared
    error of the implied GHI, so the model still minimises GHI RMSE. It
    learns *how clear the sky is* instead of absolute seasonal levels, and
    predicted peaks scale with solar geometry.
    """
    y = np.asarray(y, dtype=float)
    cs = np.asarray(clear_sky, dtype=float)
    k = np.where(cs > CLEAR_SKY_FLOOR, y / np.maximum(cs, CLEAR_SKY_FLOOR), 0.0)
    return k, cs**2


def predict_ghi(
    model: xgb.XGBRegressor, X: pd.DataFrame, clear_sky: np.ndarray | None = None
) -> np.ndarray:
    """Predict GHI, clipped at zero (irradiance cannot be negative).

    Pass ``clear_sky`` for a model trained on the clear-sky index.
    """
    raw = model.predict(X)
    if clear_sky is not None:
        cs = np.asarray(clear_sky, dtype=float)
        raw = np.where(cs > 0, raw * cs, 0.0)
    return np.clip(raw, 0.0, None)


def linear_baseline() -> Pipeline:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())


class ClimatologyBaseline:
    """Mean GHI per (month, hour, minute) slot from the training set.

    A standard reference forecast for irradiance: a useful model must beat
    the typical value for that time of day in that season.
    """

    def __init__(self) -> None:
        self.keys_: list[str] = []
        self.table_: pd.Series | None = None
        self.fallback_: float = 0.0

    def fit(self, df: pd.DataFrame, y: pd.Series) -> ClimatologyBaseline:
        self.keys_ = [k for k in ("month", "hour", "minute") if k in df.columns]
        if not self.keys_:
            raise ValueError("climatology needs at least one of month/hour/minute")
        self.table_ = y.groupby([df[k] for k in self.keys_]).mean()
        self.fallback_ = float(y.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.table_ is None:
            raise RuntimeError("ClimatologyBaseline is not fitted")
        index = (
            pd.MultiIndex.from_frame(df[self.keys_]) if len(self.keys_) > 1 else df[self.keys_[0]]
        )
        values = self.table_.reindex(index).to_numpy(dtype=float)
        return np.where(np.isnan(values), self.fallback_, values)
