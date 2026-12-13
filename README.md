# Solar Irradiance Prediction (GHI) with XGBoost

[![CI](https://github.com/Premchand006/Solar-irradiance-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Premchand006/Solar-irradiance-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Predict **Global Horizontal Irradiance (GHI, W/m²)** from 15-minute weather and
air-quality measurements: temperature, humidity, wind, precipitation and
particulate matter (PM2.5/PM10). The project is a reproducible Python package
with a command-line interface. It trains a gradient-boosted tree model
(XGBoost), validates it on chronological folds, compares it against
climatology and linear-regression baselines, and writes the metrics, the
diagnostic plots and a reusable model.

## Contents

- [Quick start](#quick-start)
- [Data format](#data-format)
- [Method](#method)
- [Results](#results)
- [Project structure](#project-structure)
- [Changes from the original notebook](#changes-from-the-original-notebook)
- [License](#license)

## Quick start

```bash
git clone https://github.com/Premchand006/Solar-irradiance-prediction.git
cd Solar-irradiance-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Train and evaluate on your data:

```bash
solar-irradiance train \
  --train data/15_min_solar_data_preprocessed.csv \
  --test  data/test_preprocessed.csv \
  --output-dir artifacts
```

You don't need the site coordinates. The pipeline infers them from the
measured irradiance (see [Method](#method)). If you know them, pass
`--latitude`, `--longitude` and `--utc-offset` to use them instead.

Predict with a trained model:

```bash
solar-irradiance predict --model-dir artifacts --input new_data.csv --output predictions.csv
```

There is no dataset yet? Generate a synthetic one with the same schema to try
the pipeline. Synthetic scores tell you nothing about real-world accuracy.

```bash
solar-irradiance make-synthetic --output-dir data/synthetic
solar-irradiance train --train data/synthetic/train.csv --test data/synthetic/test.csv \
  --latitude 20 --longitude 78 --utc-offset 5.5
```

Run `solar-irradiance train --help` for every option. Useful ones:

| Option | Effect |
| --- | --- |
| `--feature-set original` | Reproduce the notebook's feature selection |
| `--no-search` | Skip tuning and use the notebook's best parameters |
| `--n-iter`, `--cv-splits`, `--search-max-rows` | Search budget |
| `--learning-curve` | Also plot a learning curve (slow) |

## Data format

The pipeline reads two CSV files, a training period and a **later** test
period, with one row per 15-minute interval. Column names may carry units in
parentheses. They are normalised to snake_case, so
`GlobalHorizontalIrradiance(GHI)(W/m²)` becomes `global_horizontal_irradiance`.
The normalisation also works when the unit symbols were damaged by encoding
(`W/m�`).

| Column | Role |
| --- | --- |
| `GlobalHorizontalIrradiance(GHI)(W/m²)` | **Target** |
| `year`, `month`, `day`, `hour`, `minute` | Timestamp (local standard time) |
| `DirectNormalIrradiance(DNI)`, `DiffuseHorizontalIrradiance(DIF)` | Excluded: components of GHI (leakage) |
| Any other numeric column | Feature (temperature, humidity, wind, precipitation, PM2.5, PM10, …) |

The original dataset is not redistributed in this repository. Put your files in
`data/`, which git ignores.

## Method

1. **Cleaning.** Rows are sorted by timestamp and duplicate timestamps are
   dropped. Feature gaps of up to one hour are linearly interpolated. Rows with
   a missing GHI are dropped instead of imputed, so the model is never scored
   against interpolated labels.
2. **Features.** The cyclical encodings are time-of-day and day-of-year
   (sin/cos). The pipeline also adds the cosine of the solar zenith angle
   (NOAA solar-position equations) and the Haurwitz clear-sky GHI. These two
   features give the physical upper bound on irradiance at each moment.
   Without coordinates, the site is **inferred from the training data**:
   - *Longitude.* The midpoint of each day's first and last daylight
     readings is solar noon. After the equation-of-time correction it gives
     the solar-time offset, reported as an apparent longitude with UTC
     offset 0. Longitude and time zone can't be separated from irradiance,
     but they give identical solar geometry.
   - *Latitude.* It is fitted to the seasonal envelope of measured GHI.

   The estimate is written to `metrics.json`. If the fit is poor, it is
   rejected and the model trains without these two features.
   `--no-infer-location` turns inference off.
3. **Tuning.** A randomized search scores each candidate on forward-chaining
   `TimeSeriesSplit` folds, so a fold never trains on data from after its
   validation period.
4. **Training.** Early stopping on the most recent 10% of the training period
   sets the number of trees. The model is then refit on the full training
   period. The test set is never used for model selection.
5. **Evaluation.** RMSE, MAE, mean bias error and R² are reported on the test
   period, for all rows and for **daytime only**. Night rows are trivially
   zero and inflate R². The pipeline also reports error by irradiance level
   and forecast skill against a month × time-of-day **climatology** baseline.
   Predictions are clipped at 0 W/m².

### Outputs (`--output-dir`)

| File | Contents |
| --- | --- |
| `metrics.json` | Configuration, chosen hyperparameters, all metrics, SHAP importances |
| `metrics_by_range.csv` | RMSE / MAE / bias per measured-irradiance bin |
| `predictions.csv` | Timestamp, measured and predicted GHI for the test period |
| `model.json`, `metadata.json` | XGBoost model and the feature list used to load it again |
| `figures/feature_importance.png` | Gain importance, mean \|SHAP\|, cumulative SHAP share |
| `figures/prediction_diagnostics.png` | Parity hexbin, residuals, error histogram, error by level |
| `figures/test_time_series.png` | Measured vs predicted GHI over one test week |

## Results

Results from the original notebook run (651,552 training rows and 43,872 test
rows, notebook feature set, no solar-geometry features):

| Model | Test RMSE (W/m²) | Test MAE (W/m²) | Test R² |
| --- | ---: | ---: | ---: |
| Linear regression | — | — | 0.34 |
| XGBoost | 75.73 | 39.40 | 0.943 |

The hour of day and precipitation were the strongest predictors. That run
reported a cross-validated RMSE of 73.72 ± 0.39 W/m², but it used shuffled
K-fold on time-series data, so treat that figure as optimistic. The test-set
numbers above are the reliable ones. To regenerate the comparable figures,
including daytime-only metrics and the climatology skill score, run
`solar-irradiance train` with `--feature-set original` (or with the default
engineered features).

## Project structure

```text
├── src/solar_irradiance/
│   ├── cli.py          # `solar-irradiance` command (train / predict / make-synthetic)
│   ├── config.py       # Run configuration dataclasses
│   ├── data.py         # CSV loading, column normalisation, cleaning
│   ├── features.py     # Feature construction (original / engineered)
│   ├── solar.py        # Solar zenith angle and clear-sky GHI
│   ├── location.py     # Infer site latitude / solar time from GHI
│   ├── model.py        # Search, early stopping, baselines
│   ├── evaluation.py   # Metrics, daytime mask, error by irradiance level
│   ├── plots.py        # Diagnostic figures
│   ├── pipeline.py     # End-to-end run and model persistence
│   └── synthetic.py    # Synthetic dataset for tests and demos
├── tests/              # pytest suite (runs on synthetic data)
├── notebooks/original_analysis.ipynb   # Original exploratory notebook, with outputs
├── pyproject.toml
└── requirements.txt
```

Run the checks locally with `pytest` and `ruff check src tests`.

## Changes from the original notebook

The notebook in `notebooks/` is kept for reference. The package fixes these
problems in it:

- **Crash.** `gaussian_kde` was never imported, so the run stopped before the
  regression plot and the tree plot.
- **Validation leakage.** Shuffled K-fold on time-series data is replaced by
  chronological folds. Missing test-set targets are no longer interpolated
  and then scored.
- **Reproducibility.** The hyperparameter search had no random seed. The
  feature order came from a Python `set`, so it changed between runs.
- **Mislabelled output.** The "top features" ranks printed DataFrame index
  labels. The cumulative SHAP plot was labelled "variance explained". The
  prediction-interval band was drawn over unsorted x values. The tree plot
  produced an empty figure.
- **Performance.** An O(n²) KDE over 44k points is replaced by hexbin
  density. The best model is no longer trained twice. Unnecessary feature
  scaling for trees is removed. Nested parallelism no longer oversubscribes
  CPU threads. The `shap` and `statsmodels` dependencies are no longer needed:
  SHAP values come from XGBoost's built-in TreeSHAP.
- **Portability.** Hard-coded absolute Windows paths are replaced by CLI
  arguments.

## License

Released under the [MIT License](LICENSE).
