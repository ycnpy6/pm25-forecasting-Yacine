# PM2.5 forecasting — Part 2: SARIMA / SARIMAX

Model training, validation and final test for the two models assigned to Group 1. Part 1 (audit, EDA,
time-series analysis, preprocessing) is described in the [root README](../README.md).

## Reproduce

From this `part2/` folder:

```sh
pip install -r requirements.txt
python src/run.py              # full run, about 10-15 minutes; writes results/ and report/Part2_Report.pdf
python src/stats_tests.py      # rerun only the Wilcoxon tests from existing results
python src/report_builder.py   # rebuild only the PDF from existing results
```

**Report:** `Part2_Report_SARIMA_SARIMAX.pdf` is the written report. `report/Part2_Report.pdf` is the short
report regenerated automatically by `src/report_builder.py`; both give the same numbers.

`SARIMA_SARIMAX_Part2.ipynb` reads the saved results and shows the tables and figures with comments. It does
not retrain the models.

The archived results were produced with Python 3.14.6, numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2,
statsmodels 0.14.6, scikit-learn 1.9.1 and reportlab 4.5.1.

## Results

| Scheme | SARIMA RMSE | SARIMAX RMSE | SARIMA MAE | SARIMAX MAE |
| --- | --- | --- | --- | --- |
| temporal CV (mean of 5 folds, main criterion) | 10.32 | 10.31 | 5.09 | 5.19 |
| spatial CV (mean of 5 folds) | 10.05 | 10.13 | 4.82 | 4.91 |
| standard CV (mean of 5 folds, diagnostic) | 9.96 | 10.06 | 4.74 | 4.85 |
| final test (2025-01 to 2026-04, 9,221 rows) | 6.92 | 6.99 | 4.84 | 4.99 |

Units: µg/m³. Selected orders: SARIMA (1,0,1), SARIMAX (0,0,0) + exogenous inputs, no weekly seasonality.
R² ≈ 0 everywhere. Paired Wilcoxon tests (`src/stats_tests.py`, Holm-corrected) find no significant
difference in CV (five folds cannot give p < 0.0625), but SARIMA is significantly better on the final test, per
date (p_Holm < 0.001) and per station (p_Holm = 0.014). The gain is small, about 0.1 µg/m³. The notebook gives
the full interpretation.

## Data

`data/shared_cleaned_dataset.csv` and the three fold files `data/folds_{temporal,spatial,standard}.json` are used
unchanged. Do not reorder the CSV: the folds store row positions (`row_id` is checked against the row order).

## Experimental design

This implementation is a **regional daily baseline**, not a station-specific SARIMA. Daily means of the
training stations form one regional series; missing calendar dates remain missing targets and are handled by
the state-space model. Every held-out station observation receives the regional prediction for its date. This
gives a cold-start spatial baseline without estimating parameters on unseen station targets, but it cannot
represent station-specific variation.

- **Temporal folds and final test**: fixed-origin multi-step forecasts, no validation/test targets used.
  SARIMAX future inputs are training-only monthly climatologies, not observed future covariates (a conservative
  operational assumption, not a weather forecast).
- **Spatial and standard folds**: one-step fitted predictions from training-only daily means. Parameter
  estimation uses training dates across the whole development period, so these are retrospective diagnostics,
  not prospective forecasts.
- **Exogenous inputs (SARIMAX)**: temperature, pressure, wind u/v, NO2, CO, O3, AOD, standardised with training
  statistics, median-imputed, plus missingness indicators for NO2/CO/O3. Daily aggregation turns these
  indicators into regional missingness. No coordinates or IDs are predictors.
- **Order selection**: seven nonseasonal orders, plus two weekly seasonal orders only if the positive lag-7
  correlation of first differences exceeds both 0.15 and the approximate 95% white-noise threshold (at least 40
  pairs). ADF and PACF use the longest uninterrupted training segment. BIC selects the order, AIC breaks ties,
  converged fits are preferred. The top three configurations are logged. Final orders are reselected on the
  development data only; the test period is excluded from all tuning.
- **Metrics**: RMSE, MAE, R². Model comparison uses temporal mean RMSE, not test or random CV. MAPE is omitted
  because near-zero targets destabilise it. Bootstrap intervals resample the five fold metrics (seed 42), so
  they are descriptive, not independent-sample inference.
- **Learning curve**: prefixes of the last temporal training block with a fixed validation block, so the
  forecast horizon changes with the training fraction.

## Outputs (`results/`)

| File | Content |
| --- | --- |
| `results.csv`, `experiments.csv` | score per scheme, fold and model (RMSE, MAE, R², rows scored, timings) |
| `hyperparameters.csv` | every candidate order: AIC, BIC, convergence, rank |
| `summary.csv` | mean, SD and bootstrap 95% interval per scheme, model and metric |
| `comparisons.csv` | mean RMSE per scheme and optimism gaps (random CV minus temporal / spatial) |
| `predictions.csv` | row-level predictions for every fold and the test period |
| `monthly_rmse.csv`, `station_rmse.csv` | test RMSE per month and per station |
| `Exploratory_Data.csv`, `Exploratory_temporal.csv` | development-set summary; lag-7 / ADF diagnostics per fold |
| `statistical_tests.csv` | paired Wilcoxon tests SARIMA vs SARIMAX (folds, test dates, test stations), Holm-adjusted |
| `errors.csv` | failed fits (empty when all fits succeed) |
| `figures/` | ACF, PACF, scheme comparison, learning curve, test forecasts, training residuals |

The fitted final models (`SARIMA.pkl`, `SARIMAX.pkl`) are written locally but not versioned; load only
trusted pickle files.

## Limitations

The full prescribed hyperparameter grid, local perturbation experiments, station-specific models, ablation
and explainability are not implemented here. The written report `Part2_Report_SARIMA_SARIMAX.pdf` predates the
statistical tests (they are in the notebook and in `report/Part2_Report.pdf`), and its note that the Windows /
Python 3.14 environment was not verified is outdated: the archived results were regenerated there identically. Results should not be presented as fulfilling
those requirements. The station-level pipeline in the root `src/sarima.py` / `scripts/run_sarima.py` is the
starting point for station-specific models.
