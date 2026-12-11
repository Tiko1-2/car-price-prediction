"""Мониторинг модели: PSI ключевых признаков и правила реагирования на деградацию."""
import numpy as np

from src.metrics import psi_categorical, psi_numeric, psi_level

KEY_NUMERIC = ["mileage_km", "power_kw", "production_year", "mileage_per_year", "price"]
KEY_CATEGORICAL = ["make", "fuel_category"]

MAE_LIMIT = 11_000          # бизнес-порог: MAE не должна превышать 11 000 евро (N-02)
MAPE_DROP_PP = 3.0          # рост MAPE более чем на 3 п.п. относительно базовой модели
PSI_ATTENTION, PSI_ALARM = 0.1, 0.25
CONSECUTIVE = 2             # деградация должна повториться в двух порциях подряд


def compute_psi(reference, df):
    """PSI ключевых признаков порции относительно обучающей выборки."""
    rows = []
    for c in KEY_NUMERIC:
        if c not in df:
            continue
        v = psi_numeric(reference[c], df[c].to_numpy(dtype=float))
        rows.append({"feature": c, "psi": v, "level": psi_level(v)})
    for c in KEY_CATEGORICAL:
        if c not in df:
            continue
        v = psi_categorical(reference[c], df[c])
        rows.append({"feature": c, "psi": v, "level": psi_level(v)})
    return rows


def assess(metrics, psi_rows, history, base_mape):
    """Оценка состояния модели по порции.

    metrics  — метрики на порции;
    psi_rows — результат compute_psi;
    history  — статус предыдущих порций (список словарей с mae, mape, max_psi);
    base_mape — MAPE базовой модели на отложенной выборке.
    Возвращает (уровень, список сработавших правил).
    """
    prev = history[-CONSECUTIVE + 1:] if history else []
    mae = metrics["MAE"]
    mape_growth = metrics["MAPE"] - base_mape
    max_psi = max((r["psi"] for r in psi_rows), default=0.0)
    n_alarm = sum(r["psi"] > PSI_ALARM for r in psi_rows)

    def repeated(field, limit, cmp):
        return len(prev) == CONSECUTIVE - 1 and all(cmp(h[field], limit) for h in prev)

    rules = []
    if mae > MAE_LIMIT and repeated("mae", MAE_LIMIT, lambda a, b: a > b):
        rules.append(f"MAE выше {MAE_LIMIT} евро в {CONSECUTIVE} порциях подряд")
    if mape_growth > MAPE_DROP_PP and repeated("mape_growth", MAPE_DROP_PP, lambda a, b: a > b):
        rules.append(f"рост MAPE более чем на {MAPE_DROP_PP:.0f} п.п. в {CONSECUTIVE} порциях подряд")
    if n_alarm >= 2:
        rules.append("PSI выше 0,25 у двух и более ключевых признаков")
    if rules:
        return "retrain", rules

    attention = []
    if mae > MAE_LIMIT:
        attention.append(f"MAE выше {MAE_LIMIT} евро в одной порции")
    if mape_growth > MAPE_DROP_PP:
        attention.append(f"MAPE выше базовой более чем на {MAPE_DROP_PP:.0f} п.п. в одной порции")
    if max_psi > PSI_ATTENTION:
        attention.append("PSI ключевого признака выше 0,1")
    if attention:
        return "attention", attention
    return "ok", []
