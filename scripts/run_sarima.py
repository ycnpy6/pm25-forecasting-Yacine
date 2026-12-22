"""SARIMA and SARIMAX: order selection, temporal / spatial / random CV, training-set size, final test.
Run after run_eda.py and run_preprocessing.py (it reads data/processed/ and folds/).

    python scripts/run_sarima.py            # full run (about 1-2 hours on 16 cores)
    python scripts/run_sarima.py --quick    # smoke test: 4 configurations, no robustness / training-size steps

Writes in results/: results.csv, hyperparameters.csv, summary_sarima.csv, optimism_gaps.csv, training_size.csv,
test_results.csv, test_monthly_rmse.csv, error_by_group.csv, predictions_sarima.csv, experiments.csv
and figures/sarima_*.png.
"""
import argparse
import importlib.metadata as im
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402
import pandas as pd                                                          # noqa: E402

from src import sarima                                                       # noqa: E402
from src.config import DATA_PROCESSED, FIGURES, RESULTS, SEED, TARGET        # noqa: E402
from src.splits import load_folds                                            # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()
OUT = RESULTS / "quick" if args.quick else RESULTS
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(exist_ok=True)
T_START = time.time()


def section(title):
    print(f"\n{'=' * 15} {title}  [{(time.time() - T_START) / 60:.1f} min]\n", flush=True)


dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["date"], float_precision="round_trip")
test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["date"], float_precision="round_trip")
P = pd.read_csv(DATA_PROCESSED / "pm25_clean.csv", parse_dates=["date"], float_precision="round_trip")
P = P[P.station_id.isin(set(dev.station_id) | set(test.station_id))]
folds = load_folds()
print("development rows:", len(dev), "| test rows:", len(test), "| stations:", dev.station_id.nunique())
print("SARIMAX exogenous inputs:", len(sarima.EXOG), "features +", len(sarima.INDICATORS), "missingness indicators")

MODELS = {"SARIMA": False, "SARIMAX": True}
selected, hp_rows = {}, []

# ------------------------------------------------------------------ 1. order selection
for name, exog in MODELS.items():
    section(f"1. {name}: order selection by AIC (training block of temporal fold 0)")
    data = sarima.selection_data(dev, P, folds)
    print("selection stations:", len(data), "| observed days:", sum(int(y.notna().sum()) for y, _ in data.values()))
    specs = sarima.search_space(exog, n_trials=4 if args.quick else 50)
    scores = sarima.score_configs(specs, data).sort_values("mean_aic").reset_index(drop=True)
    print(scores.head(10).round(3).to_string(index=False))
    top3 = [specs[[sarima.spec_name(s) for s in specs].index(c)] for c in scores.config.head(3)]
    selected[name] = top3[0]
    print(f"selected {name}{sarima.spec_name(top3[0])}")

    # robustness (section 6.5): top 3 and their neighbours (one step above / below) on temporal CV RMSE
    cache = {}

    def cv_rmse(spec):
        key = sarima.spec_name(spec)
        if key not in cache:
            cache[key] = sarima.temporal_rmse(spec, dev, P, folds)
        return cache[key]

    for rank, spec in enumerate(top3, start=1):
        row = scores[scores.config == sarima.spec_name(spec)].iloc[0]
        base = {"model": name, "rank": rank, "config": sarima.spec_name(spec), "p": row.p, "d": sarima.D_DIFF, "q": row.q,
                "P": row.P, "D": 0, "Q": row.Q, "s": sarima.S, "trend": "c", "exog": exog, "mean_aic": row.mean_aic,
                "insample_rmse": row.insample_rmse, "selected": rank == 1}
        if args.quick:
            hp_rows.append(base)
            continue
        m, sd = cv_rmse(spec)
        nb = []
        for label, s2 in sarima.neighbours(spec):
            nm, _ = cv_rmse(s2)
            nb.append((label, sarima.spec_name(s2), nm))
        worst = max(nb, key=lambda t: t[2])
        change = 100 * (worst[2] - m) / m
        verdict = "stable" if change <= 5 else "sensitive"
        hp_rows.append({**base, "temporal_rmse_mean": m, "temporal_rmse_std": sd,
                        "neighbours": "; ".join(f"{a} {b}: {c:.3f}" for a, b, c in nb),
                        "worst_neighbour_change_pct": change, "robustness": verdict})
        print(f"  rank {rank} {sarima.spec_name(spec)}: temporal RMSE {m:.3f} +- {sd:.3f} | worst neighbour "
              f"{worst[0]} {worst[2]:.3f} ({change:+.1f}%) -> {verdict}")
    scores.insert(0, "model", name)
    scores.to_csv(OUT / f"order_search_{name}.csv", index=False)

hp = pd.DataFrame(hp_rows)
hp["search"] = "random search, 50 of 144 configurations (seed 42), score = mean AIC on the training block of temporal fold 0"
hp.to_csv(OUT / "hyperparameters.csv", index=False)

# ------------------------------------------------------------------ 2. cross-validation
section("2. Cross-validation: temporal (main), spatial, random K-fold (diagnostic)")
results, preds = [sarima.persistence(dev, folds)], []
for name, spec in selected.items():
    cv, pr = sarima.cross_validate(name, spec, dev, P, folds)
    results.append(cv)
    preds.append(pr)
results = pd.concat(results, ignore_index=True)
preds = pd.concat(preds, ignore_index=True)
results.to_csv(OUT / "results.csv", index=False)
summary, gaps = sarima.summarise(results)
summary.to_csv(OUT / "summary_sarima.csv", index=False)
gaps.to_csv(OUT / "optimism_gaps.csv", index=False)
table = summary[summary.metric == "rmse"].copy()
table["RMSE"] = table["mean"].map("{:.3f}".format) + " +- " + table["std"].map("{:.3f}".format)
table["95% CI"] = "[" + table.ci95_low.map("{:.3f}".format) + ", " + table.ci95_high.map("{:.3f}".format) + "]"
print(table.pivot(index="model", columns="scheme", values="RMSE").to_string())
print(gaps.round(3).to_string(index=False))

# ------------------------------------------------------------------ 3. training-set size
size = pd.DataFrame()
if not args.quick:
    section("3. Sensitivity to training-set size (last temporal validation block)")
    size = pd.concat([sarima.training_size(n, s, dev, P, folds) for n, s in selected.items()], ignore_index=True)
    size.to_csv(OUT / "training_size.csv", index=False)
    plt.figure(figsize=(6, 4))
    for n, g in size.groupby("model"):
        plt.plot(g.fraction * 100, g.rmse, marker="o", label=n)
    plt.xlabel("% of the training days")
    plt.ylabel("validation RMSE")
    plt.legend()
    plt.title("RMSE vs training-set size")
    plt.tight_layout()
    plt.savefig(FIGURES / "sarima_training_size.png", dpi=110)
    plt.close()

# ------------------------------------------------------------------ 4. final test period
section("4. Final test period (2025-01-01 onward), parameters estimated on all development data")
test_rows, test_preds = [], []
for name, spec in selected.items():
    pr, row, _ = sarima.final_test(name, spec, dev, test, P)
    test_rows.append(row)
    test_preds.append(pr)
    print(f"  {name}: RMSE {row['rmse']:.3f}  MAE {row['mae']:.3f}  R2 {row['r2']:.3f}")
lag = test["pm25_lag1"].fillna(dev[TARGET].mean())
test_rows.append({"model": "Persistence", "config": "y(t) = y(t-1)", **sarima.metrics(test[TARGET], lag)})
print(f"  Persistence: RMSE {test_rows[-1]['rmse']:.3f}")
pd.DataFrame(test_rows).to_csv(OUT / "test_results.csv", index=False)
test_preds = pd.concat(test_preds, ignore_index=True)
monthly = (test_preds.assign(month=test_preds.date.dt.to_period("M").astype(str))
           .groupby(["model", "month"]).apply(lambda g: np.sqrt(np.mean((g[TARGET] - g.pred) ** 2)), include_groups=False)
           .rename("rmse").reset_index())
monthly.to_csv(OUT / "test_monthly_rmse.csv", index=False)
plt.figure(figsize=(9, 4))
for n, g in monthly.groupby("model"):
    plt.plot(g.month, g.rmse, marker="o", label=n)
plt.xticks(rotation=90)
plt.ylabel("RMSE")
plt.legend()
plt.title("Monthly RMSE on the test period")
plt.tight_layout()
plt.savefig(FIGURES / "sarima_test_monthly_rmse.png", dpi=110)
plt.close()

# ------------------------------------------------------------------ 5. errors and run metadata
temporal_preds = preds[preds.scheme == "temporal"]
errors = pd.concat([sarima.error_by_group(temporal_preds).assign(data="temporal CV"),
                    sarima.error_by_group(test_preds).assign(data="test")], ignore_index=True)
errors.to_csv(OUT / "error_by_group.csv", index=False)
pd.concat([preds, test_preds.assign(scheme="test", fold=-1)]).to_csv(OUT / "predictions_sarima.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tp = temporal_preds[temporal_preds.model == "SARIMAX"]
ax[0].scatter(tp[TARGET], tp.pred, s=2, alpha=0.3)
ax[0].plot([0, 60], [0, 60], c="red")
ax[0].set_xlim(0, 60)
ax[0].set_ylim(0, 60)
ax[0].set_xlabel("observed PM2.5")
ax[0].set_ylabel("predicted PM2.5")
ax[0].set_title("SARIMAX, temporal CV")
ax[1].hist(tp[TARGET] - tp.pred, bins=100, range=(-40, 40))
ax[1].set_title("residuals (observed - predicted)")
plt.tight_layout()
plt.savefig(FIGURES / "sarima_residuals.png", dpi=110)
plt.close()

versions = {p: im.version(p) for p in ["pandas", "numpy", "scipy", "scikit-learn", "statsmodels", "joblib", "matplotlib"]}
experiments = [{"date": time.strftime("%Y-%m-%d %H:%M"), "model": n, "config": sarima.spec_name(s), "seed": SEED,
                "python": platform.python_version(), "versions": json.dumps(versions),
                "hardware": f"{platform.processor()} | {os.cpu_count()} logical cores | {platform.system()} {platform.release()}",
                "maxiter": sarima.MAXITER, "min_train_days": sarima.MIN_TRAIN_DAYS, "quick": args.quick,
                "total_runtime_min": round((time.time() - T_START) / 60, 1)} for n, s in selected.items()]
pd.DataFrame(experiments).to_csv(OUT / "experiments.csv", index=False)
section(f"done, files written to {OUT}")
