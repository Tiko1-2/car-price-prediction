"""Обучение модели v1 и запись паспорта модели.

Запуск из корня проекта:  python src/train.py
Шаги те же, что в ноутбуке выбора моделей: начальная часть данных, разбиение 80/20
со стратификацией по году выпуска, обучение HistGradientBoostingRegressor с параметрами,
найденными перебором по сетке, оценка на отложенной выборке, сохранение артефактов.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import features as F
from src import storage
from src.features import (CATEGORICAL_COLS, NUMERIC_COLS_ALL,
                          RANDOM_STATE, add_features, make_pipeline,
                          make_xy, year_bins)
from src.metrics import euro_metrics
from src.monitoring import KEY_CATEGORICAL, KEY_NUMERIC

VERSION = "v1"
MODELS = ROOT / "models"


def build_reference(df):
    """Эталонные распределения ключевых признаков обучающей выборки (для PSI)."""
    data = add_features(df)
    ref = {c: data[c].to_numpy(dtype=float) for c in KEY_NUMERIC}
    for c in KEY_CATEGORICAL:
        ref[c] = data[c].astype(str)
    return ref


def save_model(version, pipe, ref_df, passport, activate=True):
    """Сохраняет модель, эталон для PSI и паспорт; при activate=True делает версию текущей."""
    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS / f"model_{version}.joblib")
    joblib.dump(build_reference(ref_df), MODELS / f"reference_{version}.joblib")
    with open(MODELS / f"model_{version}.json", "w", encoding="utf-8") as f:
        json.dump(passport, f, ensure_ascii=False, indent=2)
    if activate:
        with open(MODELS / "current.json", "w", encoding="utf-8") as f:
            json.dump({"version": version, "model": f"models/model_{version}.joblib",
                      "reference": f"models/reference_{version}.joblib",
                      "base_mape": round(passport["validation"]["MAPE"], 2)}, f, indent=2)
    con = storage.connect()
    storage.register_model(con, passport, f"models/model_{version}.joblib")
    con.close()


def train_v1(df=None, cv_r2=None):
    """Обучает v1 на обучающей части (80 %) initial_60 и сохраняет артефакты."""
    df = pd.read_csv(ROOT / "data" / "raw" / "initial_60.csv") if df is None else df
    X, y = make_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=year_bins(df))

    pipe = make_pipeline(F.make_final_estimator())
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    metrics = euro_metrics(y_test, pipe.predict(X_test))

    passport = {
        "version": VERSION,
        "created_at": storage.now_iso(),
        "algorithm": "HistGradientBoostingRegressor",
        "params": dict(F.FINAL_MODEL_PARAMS),
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fit_seconds": round(fit_s, 2),
        "cv_r2": None if cv_r2 is None else round(cv_r2, 4),
        "target": "log1p(price)",
        "features_numeric": NUMERIC_COLS_ALL,
        "features_categorical": CATEGORICAL_COLS,
        "dropped_columns": ["id", "registration_date", "equipment_total", "model", "vehicle_type"],
        "validation": {k: round(v, 4) for k, v in metrics.items()},
        "acceptance": {"MAE_max_euro": 11000},
        "data": "data/raw/initial_60.csv (60 % of autoscout24.csv, registration up to 2022-07)",
    }
    save_model(VERSION, pipe, df.loc[X_train.index], passport)
    print(f"model_{VERSION}: train {len(X_train)}, test {len(X_test)}, fit {fit_s:.1f}s")
    print("test:", {k: round(v, 4) for k, v in metrics.items()})
    return {"pipe": pipe, "metrics": metrics, "fit_s": fit_s,
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


if __name__ == "__main__":
    train_v1()
