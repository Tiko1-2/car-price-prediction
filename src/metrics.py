"""Метрики качества и индекс стабильности населения (PSI).

MAE, RMSE и MAPE считаются в исходной шкале цены (евро) через expm1,
R² — в логарифмической шкале, как и обучение.
"""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PSI_STABLE = 0.1       # PSI < 0.1 — распределение стабильно
PSI_SIGNIFICANT = 0.25  # PSI > 0.25 — существенный сдвиг


def mae_euro(y_true_log, y_pred_log):
    return mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def rmse_euro(y_true_log, y_pred_log):
    return float(np.sqrt(mean_squared_error(np.expm1(y_true_log), np.expm1(y_pred_log))))


def mape_pct(y_true_log, y_pred_log):
    yt, yp = np.expm1(y_true_log), np.expm1(y_pred_log)
    mask = yt > 0
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100)


def euro_metrics(y_true_log, y_pred_log):
    return {
        "R2": float(r2_score(y_true_log, y_pred_log)),
        "MAE": float(mae_euro(y_true_log, y_pred_log)),
        "RMSE": rmse_euro(y_true_log, y_pred_log),
        "MAPE": mape_pct(y_true_log, y_pred_log),
    }


def psi_numeric(expected, actual, bins=10):
    """PSI для числового признака: квантильные бины по эталонной выборке."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    if len(edges) < 3:
        return 0.0
    e_hist = np.histogram(expected, edges)[0] / max(len(expected), 1)
    a_hist = np.histogram(actual, edges)[0] / max(len(actual), 1)
    e_hist = np.clip(e_hist, 1e-4, None)
    a_hist = np.clip(a_hist, 1e-4, None)
    return float(np.sum((a_hist - e_hist) * np.log(a_hist / e_hist)))


def psi_categorical(expected, actual):
    """PSI для категориального признака по долям категорий эталона."""
    import pandas as pd
    expected = expected if isinstance(expected, pd.Series) else pd.Series(expected)
    actual = actual if isinstance(actual, pd.Series) else pd.Series(actual)
    e = expected.fillna("NaN").value_counts(normalize=True).to_dict()
    a = actual.fillna("NaN").value_counts(normalize=True).to_dict()
    keys = sorted(set(e) | set(a))
    e = np.array([e.get(k, 0.0) for k in keys])
    a = np.array([a.get(k, 0.0) for k in keys])
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_level(value):
    if value < PSI_STABLE:
        return "стабильно"
    if value < PSI_SIGNIFICANT:
        return "умеренный сдвиг"
    return "существенный сдвиг"

def ks_statistic(expected, actual):
    return float(ks_2samp(np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)).statistic)
