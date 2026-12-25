# PM2.5 Forecasting in the Mediterranean Basin

Master 1 mini project, Group 1.

| Team |
| --- |
| Adjaout A Yacine |
| Admane M Houssameddine |
| Amari Manel |
| Assiakhi Rania |

**Assigned models:** SARIMA, SARIMAX

The goal is to forecast daily surface PM2.5 concentrations at ground stations around the Mediterranean from
satellite and reanalysis data (aerosol optical depth, NO2, CO, O3, temperature, pressure, wind). The repository
has two parts:

- **Part 1** (root folders): data audit, exploration, time-series analysis and leakage-free preprocessing.
- **Part 2** ([`part2/`](part2/README.md)): training, validation and final test of SARIMA and SARIMAX.

## Data

[Air Quality - Mediterranean Basin (2016-2026)](https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin-20162026/), Kaggle.

| File | Content |
| --- | --- |
| `pm25.csv` | daily PM2.5 per ground station (target, µg/m³) |
| `gee_features_daily.csv` | daily Google Earth Engine features per grid point |

License: listed as "Other (specified in description)". The data are derived from OpenAQ (CC BY 4.0),
Copernicus (open access) and NASA open data. The units of NO2, CO, O3 (mol/m²) and wind (m/s) are inferred
from the value ranges.

The raw files are not versioned. Download them and place them in `data/raw/`.

## Usage

```bash
pip install -r requirements.txt
python scripts/run_eda.py             # audit, cleaning, matching, exploration, time series
python scripts/run_preprocessing.py   # features, folds, preprocessing checks
```

Run both scripts from the project root, in this order. Together they take about 75 seconds. The random seed is
fixed at 42, so every run produces identical folds and result files.

The notebooks in `notebooks/` contain the same analyses with their results and comments. `02_timeseries.ipynb`
reads the cleaned tables, so run `run_eda.py` once before opening it.

## Structure

```
data/
  raw/                  Kaggle files (not versioned)
  processed/            cleaned and modelling tables (generated, not versioned)
notebooks/
  01_eda.ipynb          audit, cleaning, matching, exploratory analysis
  02_timeseries.ipynb   regularity, ACF/PACF, stationarity, drift, lead-lag
src/
  config.py             paths, seed, thresholds
  preprocessing.py      loading, audit, cleaning, station IDs, GEE matching, imputation, scaling, outliers
  features.py           lags, rolling statistics, differences, calendar and past-PM2.5 features
  splits.py             test period and cross-validation folds
  eda.py                exploratory analysis
  timeseries.py         time-series analysis
  utils.py              logging and figure helpers
scripts/
  run_eda.py
  run_preprocessing.py
folds/                  fold indices (JSON), shared by all models
results/                result tables (CSV)
figures/                plots
reports/                technical report
presentation/           slides
part2/                  Part 2: SARIMA / SARIMAX training, validation and test (see part2/README.md)
  data/                 shared cleaned dataset and official folds
  src/                  pipeline (run.py) and PDF report builder
  results/              scores, hyperparameters, predictions, figures
  report/               Part2_Report.pdf (auto-generated summary)
  Part2_Report_SARIMA_SARIMAX.pdf   written report for Part 2
  SARIMA_SARIMAX_Part2.ipynb
```

## Method

**Cleaning.** PM2.5 values that are missing, <= 0 or >= 500 are sentinel codes and are removed before any
analysis. Repeated readings for the same station and day are averaged.

**Station identifiers.** Some station names refer to several locations. "Barcelona", for example, covers three
stations reporting on the same days. Coordinates are clustered within each name (0.01° tolerance) to build a
reliable `station_id`.

**Matching.** Each station is assigned its nearest GEE grid point, within 0.25°, and joined on the date.
107 of 120 stations are matched.

**Time series.** PM2.5 is strongly autocorrelated from one day to the next (median lag-1 ACF of 0.65, Ljung-Box
significant at 99% of the stations tested) and stationary at most stations (ADF). This justifies temporal
validation and lagged features.

**Features.** All features use past information only and are built on a regular daily calendar per station,
so no lag crosses a missing day. Past PM2.5 is included because the task is a forecast at least one day ahead.
A second feature set without it is kept for same-day nowcasting.

**Validation.** Data from 2025-01-01 onward form the final test period and appear in no fold. Three fold sets
are saved once and reused by every model:

| Scheme | Method | Role |
| --- | --- | --- |
| temporal | `TimeSeriesSplit`, 5 folds, 1-day gap | main evaluation |
| spatial | `GroupKFold` by station, 5 folds | generalisation to unseen stations |
| standard | shuffled `KFold`, 5 folds | diagnostic only |

**Preprocessing.** Imputation, scaling and feature selection are fitted on the training fold only, inside a
scikit-learn `Pipeline`. Missing values are filled with the training median, and an indicator column flags each
filled value. KNN imputation was rejected because the gas variables are almost absent from the early folds.
Extreme PM2.5 values are kept: capping them did not consistently improve held-out error.

**Station retention.** Stations need at least 200 observed days and 30% coverage, which keeps 72 stations. The
stricter rule of 365 days and 50% coverage would keep too few.

## Outputs

| File | Content |
| --- | --- |
| `results/Exploratory_Data.csv` | audit, cleaning and matching counts, summaries, correlations, outliers, missingness |
| `results/Exploratory_temporal.csv` | timestamp quality, autocorrelation, stationarity tests, drift, lead-lag |
| `results/features.json` | feature lists and families, test start date, thresholds |
| `results/feature_selection.csv` | features retained by five selection methods |
| `folds/folds_*.json` | row indices of the temporal, spatial and standard folds |
| `data/processed/dev.csv`, `test.csv` | development and test tables for modelling |

When reading generated CSV files, pass `float_precision="round_trip"` to `pd.read_csv` to recover the exact values.

## Part 2: SARIMA and SARIMAX

```bash
cd part2
pip install -r requirements.txt
python src/run.py        # about 10-15 minutes
```

Part 2 runs on its own data folder (`part2/data/`: shared cleaned dataset and the official temporal, spatial and
standard folds) and writes everything to `part2/results/` and `part2/report/Part2_Report.pdf`. The written report is
`part2/Part2_Report_SARIMA_SARIMAX.pdf`. The models are a
regional daily baseline: one SARIMA / SARIMAX model on the daily mean of the training stations, evaluated on the
five temporal, five spatial and five standard folds, a learning curve and the final test period. The protocol,
results and limitations are in [`part2/README.md`](part2/README.md) and the notebook
`part2/SARIMA_SARIMAX_Part2.ipynb`.

| Scheme | SARIMA RMSE | SARIMAX RMSE | SARIMA MAE | SARIMAX MAE |
| --- | --- | --- | --- | --- |
| temporal CV (mean of 5 folds, main criterion) | 10.32 | 10.31 | 5.09 | 5.19 |
| spatial CV (mean of 5 folds) | 10.05 | 10.13 | 4.82 | 4.91 |
| standard CV (mean of 5 folds, diagnostic) | 9.96 | 10.06 | 4.74 | 4.85 |
| final test (2025-01 to 2026-04) | 6.92 | 6.99 | 4.84 | 4.99 |

Units: µg/m³. BIC selects SARIMA (1,0,1) and SARIMAX (0,0,0) with exogenous inputs; weekly seasonality is never
supported. R² is close to 0 in every scheme: the regional baseline does not beat the mean level, and SARIMAX gives
no gain over SARIMA when its future inputs are monthly climatologies. Paired Wilcoxon tests (Holm-corrected) show
no significant difference in CV, and a small but significant advantage for SARIMA on the final test
(about 0.1 µg/m³). Shuffled CV is slightly optimistic compared
with temporal CV.

`src/sarima.py` and `scripts/run_sarima.py` contain a station-level version (one model per station, one-step-ahead
forecasts). Only its order search (`results/order_search_SARIMA.csv`) has been run so far.

## Next steps

- Station-specific SARIMA / SARIMAX (full run of `scripts/run_sarima.py`)
- Statistical tests against the other groups' models, ablation by feature family
- Explainability (optional step of the protocol)
