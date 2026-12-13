"""Model training: chronological hyperparameter search, early stopping, baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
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


def _strided(X: pd.DataFrame, y: pd.Series, max_rows: int) -> tuple[pd.DataFrame, pd.Series]:
    """Evenly thin the data while preserving chronological order."""
    if len(X) <= max_rows:
        return X, y
    step = int(np.ceil(len(X) / max_rows))
    return X.iloc[::step], y.iloc[::step]


@dataclass
class SearchResult:
    best_params: dict[str, Any]
    best_cv_rmse: float
    cv_rmse_std: float
    n_rows: int


def tune_hyperparameters(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_iter: int,
    n_splits: int,
    max_rows: int,
    n_jobs: int,
    random_state: int,
) -> SearchResult:
    """Randomized search scored by RMSE on forward-chaining time-series folds.

    Each candidate is fitted single-threaded and candidates run in parallel,
    which avoids the thread oversubscription of nesting two ``n_jobs=-1``.
    """
    X_s, y_s = _strided(X, y, max_rows)
    search = RandomizedSearchCV(
        estimator=make_xgb(random_state=random_state, n_jobs=1),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=n_splits),
        n_jobs=n_jobs,
        random_state=random_state,
        refit=False,
    )
    logger.info(
        "hyperparameter search: %d candidates x %d folds on %d rows", n_iter, n_splits, len(X_s)
    )
    search.fit(X_s, y_s)
    best = search.best_index_
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return SearchResult(
        best_params=params,
        best_cv_rmse=float(-search.cv_results_["mean_test_score"][best]),
        cv_rmse_std=float(search.cv_results_["std_test_score"][best]),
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
) -> FitResult:
    """Pick the number of trees by early stopping on the most recent slice of
    the training data, then refit on all training rows with that many trees.

    The test set is never used for model selection.
    """
    params = {k: v for k, v in params.items() if k != "n_estimators"}
    split = int(len(X) * (1.0 - validation_fraction))
    X_fit, X_val = X.iloc[:split], X.iloc[split:]
    y_fit, y_val = y.iloc[:split], y.iloc[split:]

    probe = make_xgb(
        random_state=random_state,
        n_estimators=max_estimators,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric="rmse",
        **params,
    )
    probe.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    best_iteration = int(probe.best_iteration)
    validation_rmse = float(probe.best_score)
    logger.info(
        "early stopping: best iteration %d, validation RMSE %.3f", best_iteration, validation_rmse
    )

    final_params = {**params, "n_estimators": best_iteration + 1}
    model = make_xgb(random_state=random_state, **final_params)
    model.fit(X, y, verbose=False)
    return FitResult(model, final_params, best_iteration, validation_rmse)


def predict_ghi(model: xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """Predict GHI, clipped at zero (irradiance cannot be negative)."""
    return np.clip(model.predict(X), 0.0, None)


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
