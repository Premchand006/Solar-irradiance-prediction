from __future__ import annotations

import json

import pandas as pd
import pytest

from solar_irradiance.cli import main
from solar_irradiance.config import Location, PipelineConfig, SearchConfig
from solar_irradiance.pipeline import predict_file, run_pipeline


@pytest.fixture(scope="module")
def trained(synthetic_csvs, tmp_path_factory):
    train, test = synthetic_csvs
    out = tmp_path_factory.mktemp("artifacts")
    config = PipelineConfig(
        train_path=train,
        test_path=test,
        output_dir=out,
        location=Location(20.0, 78.0, 5.5),
        search=SearchConfig(n_iter=2, n_splits=2, n_jobs=1),
        exclude_features=("particulate_matter10",),
        early_stopping_rounds=10,
        max_estimators=300,
    )
    return run_pipeline(config), out


def test_pipeline_writes_all_artifacts(trained):
    _, out = trained
    for name in (
        "model.json",
        "metadata.json",
        "metrics.json",
        "predictions.csv",
        "metrics_by_range.csv",
    ):
        assert (out / name).is_file(), name
    for fig in ("feature_importance", "prediction_diagnostics", "test_time_series"):
        assert (out / "figures" / f"{fig}.png").is_file()
    json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_model_beats_baselines_and_predictions_are_non_negative(trained):
    summary, out = trained
    metrics = summary["metrics"]
    xgb_rmse = metrics["xgboost"]["daytime"]["rmse"]
    assert xgb_rmse < metrics["climatology"]["daytime"]["rmse"]
    assert xgb_rmse < metrics["linear_regression"]["daytime"]["rmse"]
    assert metrics["xgboost"]["all"]["r2"] > 0.9
    preds = pd.read_csv(out / "predictions.csv")
    assert (preds["predicted_ghi"] >= 0).all()


def test_saved_model_reproduces_test_predictions(trained, synthetic_csvs):
    _, out = trained
    reloaded = predict_file(out, synthetic_csvs[1])
    saved = pd.read_csv(out / "predictions.csv")
    assert reloaded["predicted_ghi"].to_numpy() == pytest.approx(
        saved["predicted_ghi"].to_numpy(), abs=1e-3
    )


def test_cli_train_and_predict_without_search(synthetic_csvs, tmp_path, capsys):
    train, test = synthetic_csvs
    out = tmp_path / "run"
    assert (
        main(
            [
                "train",
                "--train",
                str(train),
                "--test",
                str(test),
                "--output-dir",
                str(out),
                "--feature-set",
                "original",
                "--no-search",
                "--no-plots",
            ]
        )
        == 0
    )
    assert "xgboost" in capsys.readouterr().out
    pred_path = tmp_path / "pred.csv"
    assert (
        main(["predict", "--model-dir", str(out), "--input", str(test), "--output", str(pred_path)])
        == 0
    )
    assert len(pd.read_csv(pred_path)) > 0


def test_cli_requires_both_coordinates(synthetic_csvs, tmp_path):
    train, test = synthetic_csvs
    with pytest.raises(SystemExit):
        main(
            [
                "train",
                "--train",
                str(train),
                "--test",
                str(test),
                "--latitude",
                "20",
                "--output-dir",
                str(tmp_path),
            ]
        )


def test_pipeline_records_target_and_exclusions(trained):
    summary, out = trained
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["target"] == "clear_sky_index"
    assert meta["exclude_features"] == ["particulate_matter10"]
    assert "particulate_matter10" not in meta["features"]
    assert summary["model"]["target"] == "clear_sky_index"


def test_ghi_target_still_supported(synthetic_csvs, tmp_path):
    train, test = synthetic_csvs
    config = PipelineConfig(
        train_path=train,
        test_path=test,
        output_dir=tmp_path,
        target="ghi",
        search=SearchConfig(enabled=False),
        make_plots=False,
    )
    summary = run_pipeline(config)
    assert summary["model"]["target"] == "ghi"
    assert summary["metrics"]["xgboost"]["all"]["r2"] > 0.9
