"""Run configuration for the training pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

FeatureSet = Literal["engineered", "original"]
# auto: clear-sky index when solar geometry is available, else GHI
Target = Literal["auto", "ghi", "clear_sky_index"]

# Best parameters found by the randomized search in the original notebook
# (reg_lambda=5, reg_alpha=0, n_estimators=200, max_depth=8, learning_rate=0.05).
# Used when hyperparameter search is disabled.
DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "max_depth": 8,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "reg_lambda": 5.0,
    "reg_alpha": 0.0,
}


@dataclass(frozen=True)
class Location:
    """Site coordinates used to derive solar-geometry features.

    ``utc_offset`` is the offset (hours) of the timestamps in the data from UTC,
    e.g. 5.5 for IST. Timestamps are assumed to be local *standard* time.
    """

    latitude: float
    longitude: float
    utc_offset: float = 0.0

    def __post_init__(self) -> None:
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError(f"latitude must be in [-90, 90], got {self.latitude}")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError(f"longitude must be in [-180, 180], got {self.longitude}")


@dataclass(frozen=True)
class SearchConfig:
    """Randomized hyperparameter search over chronological CV folds."""

    enabled: bool = True
    n_iter: int = 30
    n_splits: int = 5
    max_rows: int = 200_000
    n_jobs: int = -1


@dataclass(frozen=True)
class PipelineConfig:
    train_path: Path
    test_path: Path
    output_dir: Path = Path("artifacts")
    feature_set: FeatureSet = "engineered"
    location: Location | None = None
    infer_location: bool = True
    target: Target = "auto"
    exclude_features: tuple[str, ...] = ()
    random_state: int = 42
    max_interpolation_gap: int = 4
    validation_fraction: float = 0.1
    early_stopping_rounds: int = 50
    max_estimators: int = 3000
    search: SearchConfig = field(default_factory=SearchConfig)
    make_plots: bool = True
    learning_curve: bool = False

    def __post_init__(self) -> None:
        if self.feature_set not in ("engineered", "original"):
            raise ValueError(f"unknown feature_set: {self.feature_set!r}")
        if self.target not in ("auto", "ghi", "clear_sky_index"):
            raise ValueError(f"unknown target: {self.target!r}")
        if not 0.0 < self.validation_fraction < 0.5:
            raise ValueError("validation_fraction must be in (0, 0.5)")
        if self.max_interpolation_gap < 0:
            raise ValueError("max_interpolation_gap must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("train_path", "test_path", "output_dir"):
            data[key] = str(data[key])
        return data
