"""SARIMA and SARIMAX, the models assigned to group 1 (sections 4.1, 6 and 6.5 of the brief).

How the models are used on this panel of stations
- One model per station, on that station's daily PM2.5 series (regular daily calendar, missing days = NaN;
  the Kalman filter skips them, so nothing is imputed in the target).
- Forecasting scenario of 02_timeseries: predict day t from PM2.5 up to day t-1 (one-step-ahead forecast)
  and, for SARIMAX, the satellite / weather features of day t.
- Parameters are estimated on the training part only. The validation days are then run through the
  Kalman filter with those FIXED parameters: each prediction uses only past readings.
- A station with too few training days (or an unseen station in spatial CV) gets the "pooled" parameters:
  the median of the parameters estimated on the training stations of the same fold.
- SARIMAX exogenous inputs = every forecasting feature except past PM2.5 (the AR terms already use it).
  Median imputation + missingness indicators for NO2/CO/O3 + standardisation, fitted on training rows only.
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import GAS, SEED, TARGET
from src.features import FEATURES_NOWCAST

EXOG = FEATURES_NOWCAST                 # 23 features, no past PM2.5
INDICATORS = [g + "_missing" for g in GAS]
S = 7                                   # weekly period, tested by AIC (P = Q = 0 means no seasonal part)
D_DIFF = 0                              # d = 0: 92% of the stations are stationary (ADF test, 02_timeseries)
MIN_TRAIN_DAYS = 100                    # fewer observed training days -> pooled parameters
MAXITER = 50
N_JOBS = -1


def make_spec(p, q, P, Q, exog):
    return {"order": (p, D_DIFF, q), "seasonal": (P, 0, Q, S), "exog": exog}


def spec_name(spec):
    p, d, q = spec["order"]
    P, D, Q, s = spec["seasonal"]
    return f"({p},{d},{q})({P},{D},{Q},{s})"


# ---------------------------------------------------------------- inputs of one station
class ExogPrep:
    """Median imputation, NO2/CO/O3 missingness indicators and standardisation, fitted on training rows only."""

    def fit(self, rows):
        self.median = rows[EXOG].median()
        filled = rows[EXOG].fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std().replace(0, 1)
        return self

    def transform(self, raw):
        out = (raw[EXOG].fillna(self.median) - self.mean) / self.std
        for g in GAS:
            out[g + "_missing"] = raw[g].isna().astype(float)
        return out


def station_inputs(P, rows, station, start, end, prep):
    """Daily target series of one station between start and end, and its exogenous matrix (or None).
    P = every clean reading of the station (the target history); rows = modelling rows (with the features)."""
    y = P.loc[P.station_id == station].set_index("date")[TARGET].sort_index()
    y = y[(y.index >= start) & (y.index <= end)]
    if len(y) == 0:
        return None, None
    days = pd.date_range(y.index.min(), end, freq="D")
    y = y.reindex(days)
    if prep is None:
        return y, None
    raw = rows.loc[rows.station_id == station].set_index("date").reindex(days)    # no GEE row -> NaN -> imputed
    return y, prep.transform(raw)


# ---------------------------------------------------------------- fit and one-step forecast
def build_model(y, X, spec):
    return SARIMAX(y, exog=X, order=spec["order"], seasonal_order=spec["seasonal"], trend="c",
                   validate_specification=False)


def constant_columns(y, X):
    """Exogenous columns that never change on the observed days of a station (for example NO2_missing = 1
    everywhere before Sentinel-5P started in 2018). Their coefficient cannot be estimated, so it is fixed to 0."""
    if X is None:
        return []
    seen = X[y.notna()]
    return [c for c in X.columns if seen[c].nunique() <= 1]


def fit_one(y, X, spec):
    """Estimate the parameters on a training series. Returns (params, aic, in-sample RMSE, seconds) or None."""
    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        model = build_model(y, X, spec)
        fixed = {c: 0.0 for c in constant_columns(y, X)}
        if fixed:
            res = model.fit_constrained(fixed, disp=False, maxiter=MAXITER)
        else:
            res = model.fit(disp=False, maxiter=MAXITER)
    except Exception:
        return None
    resid = res.resid[y.notna()]
    return res.params, res.aic, float(np.sqrt(np.mean(resid ** 2))), time.time() - t0


def predict_one(y, X, spec, params):
    """One-step-ahead forecasts with fixed parameters: the value for day t uses readings up to t-1 only."""
    warnings.filterwarnings("ignore")
    res = build_model(y, X, spec).filter(params)
    return res.get_prediction().predicted_mean


def is_stable(params):
    """AR part stationary and MA part invertible (otherwise one-step forecasts can explode)."""
    for prefix in ("ar.L", "ar.S.L", "ma.L", "ma.S.L"):
        coefs = [params[k] for k in params.index if k.startswith(prefix)]
        if not coefs:
            continue
        sign = -1 if prefix.startswith("ar") else 1
        roots = np.roots(np.r_[[sign * c for c in coefs[::-1]], 1])     # roots of 1 -/+ c1 z - ... ; must lie outside the unit circle
        if np.any(np.abs(roots) <= 1.0001):
            return False
    return True


def pooled_params(fits):
    """Median of the parameters fitted on the training stations. A coefficient-wise median of stable models is not
    always stable; in that case use the most central fitted station (smallest distance to the median)."""
    table = pd.DataFrame([f[0] for f in fits.values()])
    median = table.median()
    if is_stable(median):
        return median
    dist = ((table - median) / table.std().replace(0, 1)).abs().sum(axis=1)
    return table.iloc[int(np.argmin(dist.values))]


# ---------------------------------------------------------------- one evaluation split
def run_split(P, rows_train, rows_all, eval_rows, spec, fit_end, pred_end, start=None, fit_stations=None, mask=None):
    """Fit on the training data, predict eval_rows one step ahead.

    rows_train  modelling rows used to fit the exogenous preprocessing
    rows_all    modelling rows giving the exogenous values up to pred_end
    eval_rows   rows to predict (station_id, date, pm25)
    fit_end     last day of the target used to estimate the parameters
    fit_stations stations allowed to estimate parameters (spatial CV: the training stations only)
    mask        (station, date) pairs hidden from the model (random CV: the validation rows)
    """
    start = pd.Timestamp("1900-01-01") if start is None else start
    prep = ExogPrep().fit(rows_train) if spec["exog"] else None
    if fit_stations is None:
        fit_stations = sorted(set(rows_train.station_id))
    hidden = {}
    if mask is not None:
        for s, g in mask.groupby("station_id"):
            hidden[s] = pd.DatetimeIndex(g.date)

    def series(s, end):
        y, X = station_inputs(P, rows_all, s, start, end, prep)
        if y is not None and s in hidden:
            y = y.copy()
            y[y.index.isin(hidden[s])] = np.nan
        return y, X

    # 1) estimate parameters for every training station with enough observed days
    t0 = time.time()
    jobs = {}
    for s in fit_stations:
        y, X = series(s, fit_end)
        if y is not None and y.notna().sum() >= MIN_TRAIN_DAYS:
            jobs[s] = (y, X)
    out = Parallel(n_jobs=N_JOBS)(delayed(fit_one)(y, X, spec) for y, X in jobs.values())
    fits = {s: r for s, r in zip(jobs, out) if r is not None}
    fit_time = time.time() - t0
    if not fits:
        raise RuntimeError("no station could be fitted")
    pooled = pooled_params(fits)

    # 2) one-step forecasts for the stations to evaluate (own parameters, otherwise pooled)
    t0 = time.time()
    stations = sorted(set(eval_rows.station_id))
    tasks, n_pooled = [], 0
    for s in stations:
        y, X = series(s, pred_end)
        if s in fits:
            params = fits[s][0]
        else:
            params = pooled
            n_pooled += 1
        tasks.append((y, X, params))
    preds = Parallel(n_jobs=N_JOBS)(delayed(predict_one)(y, X, spec, p) for y, X, p in tasks)
    pred_time = time.time() - t0

    out_rows = []
    for s, pr in zip(stations, preds):
        e = eval_rows[eval_rows.station_id == s][["station_id", "date", TARGET]].copy()
        e["pred"] = pr.reindex(e.date).values
        out_rows.append(e)
    pred = pd.concat(out_rows)
    info = {"n_fitted_stations": len(fits), "n_failed_fits": len(jobs) - len(fits),
            "n_pooled_stations": n_pooled, "n_eval_stations": len(stations),
            "fit_time_s": round(fit_time, 2), "predict_time_s": round(pred_time, 2)}
    return pred, info, fits


# ---------------------------------------------------------------- the three validation schemes
def run_fold(scheme, k, dev, P, folds, spec):
    tr, va = folds[scheme][k]
    rows_tr, rows_va = dev.iloc[tr], dev.iloc[va]
    if scheme == "temporal":
        return run_split(P, rows_tr, dev, rows_va, spec, fit_end=rows_tr.date.max(), pred_end=rows_va.date.max())
    end = dev.date.max()
    if scheme == "spatial":     # unseen stations: parameters from the training stations only
        return run_split(P, rows_tr, dev, rows_va, spec, fit_end=end, pred_end=end, fit_stations=sorted(set(rows_tr.station_id)))
    # random K-fold (diagnostic): validation days hidden from the fit
    return run_split(P, rows_tr, dev, rows_va, spec, fit_end=end, pred_end=end,
                     fit_stations=sorted(set(dev.station_id)), mask=rows_va[["station_id", "date"]])


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)), "mape": float(np.mean(np.abs((y - pred) / y)) * 100), "n_val": len(y)}


def cross_validate(model_name, spec, dev, P, folds, schemes=("temporal", "spatial", "standard"), verbose=True):
    """Fold-level results (one row per scheme and fold) and the out-of-fold predictions."""
    rows, preds = [], []
    for scheme in schemes:
        if folds.get(scheme) is None:
            continue
        for k in range(len(folds[scheme])):
            pred, info, _ = run_fold(scheme, k, dev, P, folds, spec)
            m = metrics(pred[TARGET], pred["pred"])
            rows.append({"model": model_name, "scheme": scheme, "fold": k, "config": spec_name(spec),
                         **m, **info, "n_train": len(folds[scheme][k][0])})
            pred["model"], pred["scheme"], pred["fold"] = model_name, scheme, k
            preds.append(pred)
            if verbose:
                print(f"  {model_name:8s} {scheme:9s} fold {k}: RMSE {m['rmse']:.3f}  MAE {m['mae']:.3f}  R2 {m['r2']:.3f}"
                      f"  (pooled stations {info['n_pooled_stations']}/{info['n_eval_stations']}, fit {info['fit_time_s']}s)")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def persistence(dev, folds, schemes=("temporal", "spatial", "standard")):
    """Reference: tomorrow = today (pm25_lag1); training mean when yesterday is missing."""
    rows = []
    for scheme in schemes:
        if folds.get(scheme) is None:
            continue
        for k, (tr, va) in enumerate(folds[scheme]):
            v = dev.iloc[va]
            pred = v["pm25_lag1"].fillna(dev.iloc[tr][TARGET].mean())
            rows.append({"model": "Persistence", "scheme": scheme, "fold": k, "config": "y(t) = y(t-1)",
                         **metrics(v[TARGET], pred), "n_train": len(tr)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- order selection (section 6.5)
def search_space(exog, n_trials=50, seed=SEED):
    """p, q in {0..3}, P, Q in {0, 1, 2}, s = 7, d = D = 0: 144 configurations, 50 drawn at random (fixed seed)."""
    grid = [(p, q, P, Q) for p in range(4) for q in range(4) for P in range(3) for Q in range(3)]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(grid), size=min(n_trials, len(grid)), replace=False)
    return [make_spec(*grid[i], exog) for i in sorted(pick)]


def selection_data(dev, P, folds):
    """Order selection uses only the training block of the FIRST temporal fold. That block comes before every
    validation block, so no validation or test day is ever seen during the search."""
    tr, _ = folds["temporal"][0]
    rows = dev.iloc[tr]
    end = rows.date.max()
    prep = ExogPrep().fit(rows)
    data = {}
    for s in sorted(set(rows.station_id)):
        y, X = station_inputs(P, rows, s, pd.Timestamp("1900-01-01"), end, prep)
        if y is not None and y.notna().sum() >= MIN_TRAIN_DAYS:
            data[s] = (y, X)
    return data


def score_configs(specs, data):
    """Mean AIC and mean in-sample one-step RMSE over the selection stations, for each configuration."""
    jobs = [(i, s) for i in range(len(specs)) for s in data]
    out = Parallel(n_jobs=N_JOBS)(
        delayed(fit_one)(data[s][0], data[s][1] if specs[i]["exog"] else None, specs[i]) for i, s in jobs)
    res = {}
    for (i, s), r in zip(jobs, out):
        res.setdefault(i, []).append(r)
    rows = []
    for i, spec in enumerate(specs):
        ok = [r for r in res[i] if r is not None]
        rows.append({"config": spec_name(spec), "p": spec["order"][0], "q": spec["order"][2],
                     "P": spec["seasonal"][0], "Q": spec["seasonal"][2],
                     "mean_aic": np.mean([r[1] for r in ok]) if len(ok) == len(data) else np.inf,
                     "insample_rmse": np.mean([r[2] for r in ok]) if ok else np.nan,
                     "fit_failures": len(data) - len(ok), "fit_time_s": round(sum(r[3] for r in ok), 1)})
    return pd.DataFrame(rows)


def neighbours(spec):
    """One step above and below on p, q, P, Q (inside the search space)."""
    p, _, q = spec["order"]
    P, _, Q, _ = spec["seasonal"]
    out = []
    for name, lim in (("p", 3), ("q", 3), ("P", 2), ("Q", 2)):
        for step in (-1, 1):
            v = {"p": p, "q": q, "P": P, "Q": Q}
            v[name] += step
            if 0 <= v[name] <= lim:
                out.append((f"{name}{'+' if step > 0 else '-'}1", make_spec(v["p"], v["q"], v["P"], v["Q"], spec["exog"])))
    return out


def temporal_rmse(spec, dev, P, folds):
    cv, _ = cross_validate("tmp", spec, dev, P, folds, schemes=("temporal",), verbose=False)
    return cv.rmse.mean(), cv.rmse.std()


# ---------------------------------------------------------------- summaries (sections 6.3, 6.4.1, 7.2)
def bootstrap_ci(values, n=10000, seed=SEED):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarise(results):
    rows = []
    for (model, scheme), g in results.groupby(["model", "scheme"], sort=False):
        for m in ("rmse", "mae", "r2", "mape"):
            lo, hi = bootstrap_ci(g[m])
            rows.append({"model": model, "scheme": scheme, "metric": m, "mean": g[m].mean(), "std": g[m].std(),
                         "ci95_low": lo, "ci95_high": hi, "cv_pct": 100 * g[m].std() / abs(g[m].mean())})
    out = pd.DataFrame(rows)
    gaps = []
    for model, g in out[out.metric == "rmse"].groupby("model", sort=False):
        r = g.set_index("scheme")["mean"]
        if "standard" in r and "temporal" in r:
            gaps.append({"model": model, "gap": "random - temporal", "rmse_difference": r["standard"] - r["temporal"]})
        if "standard" in r and "spatial" in r:
            gaps.append({"model": model, "gap": "random - spatial", "rmse_difference": r["standard"] - r["spatial"]})
    return out, pd.DataFrame(gaps)


def error_by_group(pred):
    """RMSE / MAE by PM2.5 level and by season (section 9.1, error analysis)."""
    p = pred.copy()
    p["level"] = pd.cut(p[TARGET], [0, 10, 25, 50, np.inf], labels=["<10", "10-25", "25-50", ">50"])
    p["season"] = p.date.dt.month.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                       6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    rows = []
    for by in ("level", "season"):
        for (model, grp), g in p.groupby(["model", by], observed=True, sort=False):
            rows.append({"model": model, "group_by": by, "group": grp, "n": len(g),
                         "rmse": np.sqrt(np.mean((g[TARGET] - g.pred) ** 2)), "mae": np.mean(np.abs(g[TARGET] - g.pred)),
                         "mean_error": np.mean(g.pred - g[TARGET])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training-set size (section 6.4.2)
def training_size(model_name, spec, dev, P, folds, fractions=(0.10, 0.25, 0.50, 0.75, 1.00)):
    """Validation block = the last temporal validation block. Training = the f most recent share of the development
    days before it (chronological, the 1-day gap kept), so only the amount of history changes."""
    tr, va = folds["temporal"][-1]
    block = dev.iloc[va]
    train_days = np.sort(dev.iloc[tr].date.unique())
    rows = []
    for f in fractions:
        start = pd.Timestamp(train_days[int(round((1 - f) * len(train_days)))] if f < 1 else train_days[0])
        rows_tr = dev.iloc[tr]
        rows_tr = rows_tr[rows_tr.date >= start]
        pred, info, _ = run_split(P, rows_tr, dev, block, spec, fit_end=rows_tr.date.max(),
                                  pred_end=block.date.max(), start=start)
        rows.append({"model": model_name, "fraction": f, "train_from": start.date(), "train_rows": len(rows_tr),
                     **metrics(pred[TARGET], pred["pred"]), **info})
        print(f"  {model_name:8s} {int(f*100):3d}% of the training days: RMSE {rows[-1]['rmse']:.3f}"
              f"  (pooled stations {info['n_pooled_stations']}/{info['n_eval_stations']})")
    out = pd.DataFrame(rows)
    out["rmse_gain_vs_previous_pct"] = -out.rmse.pct_change() * 100
    return out


# ---------------------------------------------------------------- final test period (section 6.4.3)
def final_test(model_name, spec, dev, test, P):
    """Parameters estimated on the whole development period, then one-step forecasts through the test period."""
    rows_all = pd.concat([dev, test], ignore_index=True)
    pred, info, fits = run_split(P, dev, rows_all, test, spec, fit_end=dev.date.max(), pred_end=test.date.max())
    pred["model"] = model_name
    return pred, {"model": model_name, "config": spec_name(spec), **metrics(pred[TARGET], pred["pred"]), **info}, fits
