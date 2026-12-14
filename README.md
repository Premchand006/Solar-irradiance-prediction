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
solar-irradiance train --train data/open_meteo/train.csv --test data/open_meteo/test.csv \
  --exclude-features particulate_matter2_5 particulate_matter10
```

`--exclude-features` drops PM2.5 and PM10 because ERA5 irradiance is
computed with a fixed aerosol climatology. In this dataset, PM therefore has
no causal link to GHI (see [Results](#results)). Keep PM when your GHI is
measured at the ground.

To use your own data, pass your CSV files to `--train` and `--test` (see
[Data format](#data-format)). You don't need the site coordinates: the
pipeline infers them from the irradiance (see [Method](#method)). If you know
them, pass `--latitude`, `--longitude` and `--utc-offset` to use them instead.

Predict with a trained model:

```bash
solar-irradiance predict --model-dir artifacts --input new_data.csv --output predictions.csv
```

To follow the same run step by step, with plots and an error breakdown by
month, install the notebook extra and open
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb):

```bash
pip install -e ".[notebook]"
jupyter lab notebooks/analysis.ipynb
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
| `--exclude-features NAME …` | Leave out features (normalised names) |
| `--target {auto,ghi,clear_sky_index}` | Model target; `auto` uses the clear-sky index when solar geometry is available |
| `--no-search` | Skip tuning and use the notebook's best parameters |
| `--n-iter`, `--cv-splits`, `--search-max-rows` | Search budget |
| `--learning-curve` | Also plot a learning curve (slow) |

## Dataset

`solar-irradiance download` builds the reference dataset from
[Open-Meteo](https://open-meteo.com/). It is free and needs no API key.

- **Site.** Bhadla Solar Park, Rajasthan, India (27.54° N, 71.92° E), one of
  the largest solar parks in the world. Timestamps are in IST (UTC+5:30), so
  hourly values fall at half past each local hour.
- **Weather and irradiance.** ECMWF ERA5 reanalysis, hourly: GHI, DNI, DHI,
  temperature, relative humidity, dew point, wind speed at 10 m and 100 m,
  wind direction, rain, surface pressure, total/low/mid/high cloud cover and
  column water vapour.
- **Timing.** Every variable is fetched in UTC, where each value belongs to
  an exact UTC hour, and then stamped with the site's local standard time.
  Asking Open-Meteo for a half-hour time zone such as IST directly labels
  every value 30 minutes earlier than the moment it describes. Irradiance uses
  the `*_instant` variables, which describe the same moment as the weather
  columns. The plain irradiance variables are means over the preceding hour
  and peak 30 minutes after solar noon. Every download measures the alignment
  and logs a warning above 10 minutes. The reference data's GHI peaks 5
  minutes after computed solar noon, a small lag in Open-Meteo's derived
  instant values that also appears at four other ERA5 sites.
- **Why ERA5 is pinned.** Open-Meteo's default "best match" serves the
  operational ECMWF IFS analysis at this site, and that model is upgraded
  over time. On cloud-free June middays its irradiance rose from about
  832–844 W/m² (2024–2025) to 897 W/m² (2026), while ERA5 stayed at 941–963
  W/m². The step change caused a −39 W/m² peak bias that no model could
  learn. A reanalysis runs one frozen model version for its whole record.
  `--model` selects another archive model if needed.
- **Air quality.** Copernicus CAMS PM2.5 and PM10. The global history starts
  in mid-2022, which sets the start of the dataset.
- **Gap.** Open-Meteo's ERA5 has no column water vapour for January–June
  2024. Those values stay missing, and XGBoost routes missing values down a
  learned branch.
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
2. **Features.**
   - *Time of day.* A cyclical (sin/cos) encoding.
   - *Solar geometry.* The cosine of the solar zenith angle (NOAA
     solar-position equations) and the Haurwitz clear-sky GHI, the physical
     upper bound on irradiance at each moment. When these are available they
     replace month and day-of-year. Season identifiers let trees memorise
     each season's typical cloudiness, which fails in an unusual year.
   - *Trailing weather.* 1- and 3-hour changes in temperature and humidity,
     24-hour temperature range, 24-hour mean humidity and 24-hour rain total.
     They use only current and past rows, and a test enforces that. Sunshine
     heats the surface, so temperature tendency and daily range are classic
     clearness proxies (Bristow–Campbell).

   Without coordinates, the site is **inferred from the training data**:
   - *Solar time.* Each day's irradiance-weighted time centroid,
     Σt·GHI / ΣGHI, is solar noon. This holds at any sampling rate. After the
     equation-of-time correction it gives the solar-time offset, reported as
     an apparent longitude with UTC offset 0. Longitude and time zone can't be
     separated from irradiance, but they give identical solar geometry. The
     estimate also absorbs the data's timestamp convention.
   - *Latitude.* When the data has DNI and DHI, the closure
     GHI = DNI·cos(z) + DHI gives the sun's zenith angle for every sunlit
     reading. Latitude is then a least-squares fit of those angles, with any
     time offset of the beam data fitted alongside. On ERA5 data at five
     sites (Bhadla, Adelaide, Riyadh, Seville, Boulder) this recovers latitude
     within 0.2°. DNI and DHI are used only for this, never as model features.
     Without them, latitude is fitted to the seasonal change in day length
     (hours with GHI above 5 W/m²). With hourly data that is typically good
     to about 1°.

   The estimate is written to `metrics.json`. If the fit is poor, it is
   rejected and the model trains without these two features.
   `--no-infer-location` turns inference off.
3. **Target.** With solar geometry available, the model predicts the
   **clear-sky index** k = GHI / GHI_clear instead of GHI itself, with sample
   weights GHI_clear². The weighted squared error of k equals the squared
   error of the implied GHI, so the model still minimises GHI RMSE. It
   learns *how clear the sky is*, and predicted peaks scale with sun
   geometry instead of being capped at the training seasons' levels.
4. **Tuning.** A randomized search scores each candidate on forward-chaining
   `TimeSeriesSplit` folds, so a fold never trains on data from after its
   validation period. Candidates are scored with the same weighted RMSE.
5. **Training.** Early stopping on the most recent 10% of the training period
   sets the number of trees. The model is then refit on the full training
   period. The test set is never used for model selection.
6. **Evaluation.** RMSE, MAE, mean bias error and R² are reported on the test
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

These results come from the reference dataset (Bhadla, hourly ERA5), using
the training command in [Quick start](#quick-start). The run takes a few
minutes. Every score is on the test year, September 2025 to August 2026,
which the model never saw during tuning or training. Daytime covers the
4,394 test hours with the sun above the horizon.

| Model | RMSE (W/m²) | MAE (W/m²) | R² | Daytime RMSE | Daytime MAE | Daytime R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | **23.06** | **9.05** | **0.995** | **32.55** | **18.05** | **0.987** |
| Linear regression | 43.40 | 26.73 | 0.981 | 58.03 | 41.40 | 0.960 |
| Climatology (month × hour mean) | 50.03 | 22.04 | 0.975 | 70.64 | 43.83 | 0.940 |

XGBoost reduces RMSE by **54%** compared with climatology. The overall bias
is −1.1 W/m², and the fit of predicted against measured has a slope of 0.992.

### What each change contributed

Each row adds one change to the row above. All rows use the same test year,
the same search budget and seed, and the same ERA5 download as the results
above. The final row matches the pipeline run to within 0.01 W/m².

| Model | Daytime RMSE | Daytime MAE | Bias where GHI ≥ 600 W/m² |
| --- | ---: | ---: | ---: |
| Previous model (GHI target, season ids, PM, no clouds) | 50.00 | 30.54 | −23.8 |
| + clear-sky-index target, trailing weather, no PM, no season ids | 46.38 | 27.56 | −18.8 |
| + cloud cover | 34.38 | 19.47 | −10.1 |
| + column water vapour and dew point (final) | **32.54** | **18.04** | **−7.3** |

- **Peak under-prediction.** The −39 W/m² bias in the first version had two
  causes. The first was a model upgrade inside the default data source (see
  [Dataset](#dataset)). The second was missing information: the inputs
  described no clouds and no water vapour, the main atmospheric controls on
  surface irradiance. In the old data, summer 2026 was 4–6% brighter at
  *equal* cloud cover and water vapour, which nothing in the inputs could
  explain. With consistent data and both drivers as inputs, the bias above
  600 W/m² is −7.2 W/m² (1,800 hours) and the 300–600 W/m² bin is unbiased.
- **PM2.5/PM10.** Adding them made the model slightly worse (tested on the
  earlier IFS data: daytime RMSE 39.03 vs 38.87 W/m²). ERA5 radiation
  uses a fixed aerosol climatology, so CAMS particulate matter carries no
  real signal for this target, and its levels doubled in the test year.
- **Strongest predictors.** Column water vapour, dew point, mid-level and
  total cloud cover, and the 3-hour temperature change, by mean \|SHAP\|
  in W/m².
- **Inferred location.** With no coordinates given, the pipeline inferred a
  latitude of 27.47° from the beam/diffuse closure. The true value is 27.54°;
  the ERA5 grid cell that Open-Meteo serves for the site is centred at 27.50°,
  and the data can't resolve finer than that. The day-length fallback would
  have given 27.3°. The apparent longitude of −11.89° corresponds to 70.61° E
  in IST (true 71.92° E). The 1.3° difference is the 5-minute lag of the
  instant irradiance described in [Dataset](#dataset), which the solar-time
  features follow. Solar noon was consistent to ±1.7 min.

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
│   ├── download.py     # Reference dataset from Open-Meteo (pinned ERA5 + CAMS)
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
├── notebooks/analysis.ipynb   # Step-by-step walkthrough using the package, with outputs
├── pyproject.toml
└── requirements.txt
```

Run the checks locally with `pytest` and `ruff check src tests notebooks`.

## Changes from the original notebook

The project started as a single notebook. Its code is in the git history
(`git show 4982c6e:final.ipynb`). [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)
now runs the package step by step instead. The package fixes these problems
in the original:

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
