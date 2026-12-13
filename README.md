# Solar Irradiance Prediction (GHI) with XGBoost

[![CI](https://github.com/Premchand006/Solar-irradiance-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Premchand006/Solar-irradiance-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Predict **Global Horizontal Irradiance (GHI, W/m²)** from 15-minute or hourly
weather and air-quality data: temperature, humidity, wind, precipitation and
particulate matter (PM2.5/PM10). The project is a reproducible Python package
with a command-line interface. It trains a gradient-boosted tree model
(XGBoost), validates it on chronological folds, compares it against
climatology and linear-regression baselines, and writes the metrics, the
diagnostic plots and a reusable model.

## Contents

- [Quick start](#quick-start)
- [Dataset](#dataset)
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

Download the reference dataset (about 3 minutes, no API key), then train and
evaluate:

```bash
solar-irradiance download --output-dir data/open_meteo
solar-irradiance train --train data/open_meteo/train.csv --test data/open_meteo/test.csv
```

To use your own data, pass your CSV files to `--train` and `--test` (see
[Data format](#data-format)). You don't need the site coordinates: the
pipeline infers them from the irradiance (see [Method](#method)). If you know
them, pass `--latitude`, `--longitude` and `--utc-offset` to use them instead.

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

## Dataset

`solar-irradiance download` builds the reference dataset from
[Open-Meteo](https://open-meteo.com/). It is free and needs no API key.

- **Site.** Bhadla Solar Park, Rajasthan, India (27.54° N, 71.92° E), one of
  the largest solar parks in the world. Timestamps are in IST (UTC+5:30).
- **Weather and irradiance.** ECMWF ERA5 reanalysis, hourly: GHI, DNI, DHI,
  temperature, relative humidity, wind speed at 10 m and 100 m, wind
  direction, rain and surface pressure. The download uses the instantaneous
  irradiance variables, so every column refers to the same moment.
- **Air quality.** Copernicus CAMS PM2.5 and PM10. The global history starts
  in mid-2022, which sets the start of the dataset.
- **Split.** Training covers September 2022 to August 2025 (26,304 hours).
  Testing covers September 2025 to August 2026 (8,760 hours), a full later
  year, so every season is tested on unseen data.

The column names follow the original project's schema, so the same pipeline
reads both. ERA5 irradiance is modelled, not measured at the ground: scores
describe how well GHI is recovered from the other variables. They are not a
validation against a pyranometer. Use `--latitude`, `--longitude`, `--start`,
`--split` and `--end` to build the same dataset for another site or period.

Data by [Open-Meteo](https://open-meteo.com/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains
modified Copernicus Climate Change Service (ERA5) and Copernicus Atmosphere
Monitoring Service (CAMS) information. The data files are not committed;
`download` regenerates them.

## Data format

The pipeline reads two CSV files, a training period and a **later** test
period, with one row per time step (15 minutes or 1 hour). Column names may carry units in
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

Put your own files in `data/`, which git ignores. The dataset used by the
original notebook is not available, so this repository does not include it.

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
   - *Solar time.* Each day's irradiance-weighted time centroid,
     Σt·GHI / ΣGHI, is solar noon. This holds at any sampling rate. After the
     equation-of-time correction it gives the solar-time offset, reported as
     an apparent longitude with UTC offset 0. Longitude and time zone can't be
     separated from irradiance, but they give identical solar geometry. The
     estimate also absorbs the data's timestamp convention.
   - *Latitude.* It is fitted to the seasonal change in day length (hours
     with GHI above 5 W/m²), which barely depends on cloud or haze.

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

These results come from the reference dataset (Bhadla, hourly), using
`solar-irradiance train` with default settings. Training takes about 80 s on
a 22-thread CPU. Every score is on the test year, September 2025 to
August 2026, which the model never saw during tuning or training.

| Model | RMSE (W/m²) | MAE (W/m²) | R² | Daytime RMSE | Daytime MAE | Daytime R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | **37.37** | **17.18** | **0.984** | **52.77** | **34.15** | **0.963** |
| Linear regression | 43.91 | 24.74 | 0.978 | 61.07 | 43.73 | 0.950 |
| Climatology (month × hour mean) | 47.08 | 21.78 | 0.975 | 66.47 | 43.34 | 0.941 |

- **Skill.** XGBoost reduces RMSE by **20.6%** compared with climatology.
  Daytime covers the 4,394 test hours with the sun above the horizon.
- **Inferred location.** With no coordinates given, the pipeline inferred a
  latitude of 27.0° (true 27.54°). Solar noon was consistent to ±1.5 min
  across 1,096 days. The inferred solar time is about 23 min off Bhadla's
  geographic solar noon, an offset carried in the source data's timestamps.
  This is why the inferred location scored slightly better (daytime MAE
  34.15 W/m²) than the true coordinates (36.25 W/m²). Without solar
  features, the daytime MAE is 36.12 W/m².
- **Strongest predictors.** Clear-sky GHI, the solar zenith angle and time
  of day, followed by relative humidity and temperature (mean \|SHAP\|).
- **Known weakness.** The model under-predicts the brightest hours, by
  −39 W/m² on average above 600 W/m² (see `metrics_by_range.csv`). The test
  year had brighter peaks than the three training years. Cloud and aerosol
  optical depth are not among the inputs, which also limits the skill.

![Prediction diagnostics](docs/figures/prediction_diagnostics.png)
![Measured vs predicted GHI over one test week](docs/figures/test_time_series.png)
![Feature importance](docs/figures/feature_importance.png)

### Original notebook

The original notebook used a 15-minute dataset that is no longer available
(651,552 training and 43,872 test rows). It reported a test RMSE of
75.73 W/m², a test MAE of 39.40 W/m² and a test R² of 0.943, with a
linear-regression R² of 0.34. Its cross-validated RMSE of 73.72 W/m² came
from shuffled K-fold on time-series data, so it is optimistic. These numbers
can't be compared directly with the table above, because the site,
resolution and period differ.

## Project structure

```text
├── src/solar_irradiance/
│   ├── cli.py          # `solar-irradiance` command (download / train / predict / make-synthetic)
│   ├── download.py     # Reference dataset from Open-Meteo (ERA5 + CAMS)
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
├── docs/figures/       # Figures from the reference run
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
