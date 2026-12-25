"""Paired Wilcoxon signed-rank tests, SARIMA vs SARIMAX, with Holm correction.

Reads results/results.csv and results/predictions.csv, writes results/statistical_tests.csv.
Run from part2/: python src/stats_tests.py
"""
import pandas as pd
from scipy.stats import wilcoxon

from config import R


def holm(pvalues):
    # Holm step-down correction, returns adjusted p-values in the original order
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m = len(pvalues)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * pvalues[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted


def add_test(rows, name, unit, a, b):
    # a = SARIMA errors, b = SARIMAX errors, paired; negative median difference favours SARIMA
    diff = a - b
    stat, p = wilcoxon(a, b)
    rows.append(dict(test=name, unit=unit, n_pairs=len(diff), sarima_mean=a.mean(), sarimax_mean=b.mean(),
                     median_diff=diff.median(), sarima_better_share=(diff < 0).mean(), statistic=stat, p_value=p))


def run():
    results = pd.read_csv(R / 'results.csv')
    predictions = pd.read_csv(R / 'predictions.csv', parse_dates=['date'])
    rows = []

    # 1. fold RMSE per cross-validation scheme (5 pairs each)
    for scheme in ['temporal', 'spatial', 'standard']:
        part = results[results.scheme == scheme]
        table = part.pivot(index='fold', columns='model', values='rmse')
        add_test(rows, scheme + ' CV: fold RMSE', 'fold', table['SARIMA'], table['SARIMAX'])

    # 2. final test: absolute errors averaged per date
    # (all stations get the same regional forecast on a date, so dates are the paired units)
    test = predictions[predictions.scheme == 'test'].copy()
    test['abs_error'] = (test.target - test.prediction).abs()
    daily = test.groupby(['date', 'model']).abs_error.mean().unstack()
    add_test(rows, 'final test: daily MAE', 'date', daily['SARIMA'], daily['SARIMAX'])

    # 3. final test: RMSE per station
    test['sq_error'] = (test.target - test.prediction) ** 2
    station = test.groupby(['id', 'model']).sq_error.mean().pow(0.5).unstack()
    add_test(rows, 'final test: station RMSE', 'station', station['SARIMA'], station['SARIMAX'])

    out = pd.DataFrame(rows)
    out['p_holm'] = holm(list(out.p_value))
    out['significant_5pct'] = out.p_holm < 0.05
    out.to_csv(R / 'statistical_tests.csv', index=False)
    return out


if __name__ == '__main__':
    print(run().round(4).to_string())
