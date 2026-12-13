"""Diagnostic figures. All functions draw on explicit figures and close them."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, learning_curve

from solar_irradiance.evaluation import metrics_by_range, regression_metrics

UNIT = "W/m²"
DPI = 150


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def shap_importance(
    model: xgb.XGBRegressor, X: pd.DataFrame, scale: np.ndarray | None = None
) -> pd.Series:
    """Mean |SHAP| per feature using XGBoost's exact TreeSHAP (``pred_contribs``).

    For a clear-sky-index model pass ``scale`` = clear-sky GHI per row: the
    prediction is GHI_clear * sum(contributions), so scaled values are each
    feature's contribution in W/m².
    """
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    if scale is not None:  # last column (bias term) was dropped above
        contribs = contribs * np.asarray(scale, dtype=float)[:, None]
    values = np.abs(contribs).mean(axis=0)
    return pd.Series(values, index=X.columns).sort_values(ascending=False)


def plot_feature_importance(
    model: xgb.XGBRegressor, shap_values: pd.Series, path: Path, top: int = 15
) -> Path:
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    gain = gain.sort_values(ascending=False).head(top)
    shap_top = shap_values.head(top)
    cumulative = shap_values.cumsum() / shap_values.sum()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].barh(gain.index[::-1], gain.to_numpy()[::-1], color="#4C72B0")
    axes[0].set_title("XGBoost gain importance")
    axes[0].set_xlabel("Average gain per split")

    axes[1].barh(shap_top.index[::-1], shap_top.to_numpy()[::-1], color="#55A868")
    axes[1].set_title("Mean |SHAP value|")
    axes[1].set_xlabel(f"Mean absolute contribution ({UNIT})")

    k = np.arange(1, len(cumulative) + 1)
    axes[2].plot(k, cumulative.to_numpy(), "o-", color="#8172B2")
    for level, colour in ((0.95, "#C44E52"), (0.99, "#DD8452")):
        n = int(np.argmax(cumulative.to_numpy() >= level)) + 1
        axes[2].axhline(
            level, ls="--", color=colour, label=f"{level:.0%} reached with {n} features"
        )
    axes[2].set_title("Cumulative share of mean |SHAP|")
    axes[2].set_xlabel("Number of features (ranked)")
    axes[2].set_ylabel("Cumulative share")
    axes[2].legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_prediction_diagnostics(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> Path:
    """Hexbin parity plot, residuals, error histogram and RMSE per irradiance bin.

    Hexbin density replaces per-point KDE scatter: O(n) instead of O(n²).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_pred - y_true
    m = regression_metrics(y_true, y_pred)
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    lo, hi = 0.0, float(max(y_true.max(), y_pred.max())) * 1.02

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ax = axes[0, 0]
    hb = ax.hexbin(y_true, y_pred, gridsize=60, bins="log", mincnt=1, cmap="viridis")
    fig.colorbar(hb, ax=ax, label="count (log)")
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="ideal (y = x)")
    ax.plot(
        [lo, hi],
        [slope * lo + intercept, slope * hi + intercept],
        "-",
        color="orange",
        lw=1.5,
        label=f"fit: y = {slope:.3f}x + {intercept:.1f}",
    )
    ax.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel=f"Measured GHI ({UNIT})",
        ylabel=f"Predicted GHI ({UNIT})",
        title="Predicted vs measured",
    )
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    ax.text(
        0.03,
        0.97,
        f"RMSE = {m['rmse']:.1f} {UNIT}\nMAE = {m['mae']:.1f} {UNIT}\n"
        f"MBE = {m['mbe']:.1f} {UNIT}\nR² = {m['r2']:.3f}\nn = {m['n']:,}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    ax = axes[0, 1]
    hb = ax.hexbin(y_pred, resid, gridsize=60, bins="log", mincnt=1, cmap="magma")
    fig.colorbar(hb, ax=ax, label="count (log)")
    ax.axhline(0, color="r", ls="--", lw=1)
    ax.set(
        xlabel=f"Predicted GHI ({UNIT})",
        ylabel=f"Residual, predicted − measured ({UNIT})",
        title="Residuals vs prediction",
    )

    ax = axes[1, 0]
    ax.hist(resid, bins=80, color="#55A868", alpha=0.85)
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.set(xlabel=f"Residual ({UNIT})", ylabel="count", title="Residual distribution")

    ax = axes[1, 1]
    by_range = metrics_by_range(y_true, y_pred)
    ax.bar(by_range.index, by_range["rmse"], color="#4C72B0", label="RMSE")
    ax.bar(by_range.index, by_range["mbe"], color="#DD8452", alpha=0.8, label="MBE")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel=f"Measured GHI bin ({UNIT})", ylabel=UNIT, title="Error by irradiance level")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()

    fig.tight_layout()
    return _save(fig, path)


def plot_time_series(
    timestamps: pd.Series, y_true: np.ndarray, y_pred: np.ndarray, path: Path, days: int = 7
) -> Path:
    """Overlay of measured and predicted GHI for a window from the middle of the test set."""
    ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
    start = ts.iloc[len(ts) // 2].normalize()
    window = ((ts >= start) & (ts < start + pd.Timedelta(days=days))).to_numpy()
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(ts[window], np.asarray(y_true)[window], color="k", lw=1.2, label="measured")
    ax.plot(
        ts[window],
        np.asarray(y_pred)[window],
        color="#C44E52",
        lw=1.2,
        alpha=0.9,
        label="predicted",
    )
    ax.set(ylabel=f"GHI ({UNIT})", title=f"Test period sample ({days} days from {start:%Y-%m-%d})")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    return _save(fig, path)


def plot_learning_curve(
    model: xgb.XGBRegressor, X: pd.DataFrame, y: pd.Series, path: Path, n_splits: int = 5
) -> Path:
    """Learning curve over forward-chaining time-series folds."""
    sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=TimeSeriesSplit(n_splits=n_splits),
        train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for scores, label, colour in (
        (train_scores, "training", "#4C72B0"),
        (val_scores, "validation", "#C44E52"),
    ):
        mean, std = -scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, "o-", color=colour, label=label)
        ax.fill_between(sizes, mean - std, mean + std, color=colour, alpha=0.15)
    ax.set(xlabel="Training rows", ylabel=f"RMSE ({UNIT})", title="Learning curve (time-series CV)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)
