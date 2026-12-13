from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

from solar_irradiance.synthetic import make_synthetic_dataset

matplotlib.use("Agg")


@pytest.fixture(scope="session")
def synthetic_csvs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A small chronological train/test pair with the raw (unit-bearing) schema."""
    root = tmp_path_factory.mktemp("data")
    train = make_synthetic_dataset("2021-01-01", days=40, seed=1)
    test = make_synthetic_dataset("2021-02-10", days=10, seed=2)
    train_path, test_path = root / "train.csv", root / "test.csv"
    train.to_csv(train_path, index=False, encoding="utf-8")
    test.to_csv(test_path, index=False, encoding="utf-8")
    return train_path, test_path
