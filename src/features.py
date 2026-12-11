"""Признаки, целевая переменная и пайплайн предобработки.

Одиный источник признакового описания для ноутбука, обучения и обработки порций:
одни и те же константы и функции применяются и при обучении, и при инференсе.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CURRENT_YEAR = 2026

TARGET = "log_price"
PRICE = "price"

DROP_COLS = ["id", "registration_date", "price", "equipment_total",
             "log_price", "model", "vehicle_type"]

NEW_NUMERIC = ["production_year", "age", "mileage_per_year", "power_hp"]
NUMERIC_COLS = [
    "mileage_km", "power_kw", "nr_seats", "nr_doors", "cylinders",
    "cylinders_volume_cc", "production_year", "age", "mileage_per_year", "power_hp",
    "equipment_comfort_count", "equipment_entertainment_count",
    "equipment_extra_count", "equipment_safety_count",
]
BOOLEAN_COLS = [
    "has_particle_filter", "is_used", "is_new", "is_preregistered",
    "had_accident", "has_full_service_history", "is_rental",
]
CATEGORICAL_COLS = ["make", "body_type", "transmission", "drive_train", "fuel_category"]
NUMERIC_COLS_ALL = NUMERIC_COLS + BOOLEAN_COLS

# Параметры итоговой модели, найденные перебором по сетке (ноутбук выбора модели)
FINAL_MODEL_PARAMS = dict(learning_rate=0.1, max_depth=5, max_iter=300, min_samples_leaf=20)


def add_features(df):
    """Производные признаки и логарифмированная цель. Возвращает копию."""
    df = df.copy()
    df["registration_date"] = pd.to_datetime(df["registration_date"], errors="coerce")
    df["production_year"] = df["registration_date"].dt.year
    df["age"] = (CURRENT_YEAR - df["production_year"]).clip(lower=0)
    df["mileage_per_year"] = df["mileage_km"] / df["age"].clip(lower=1)
    df["power_hp"] = df["power_kw"] * 1.34102
    df["log_price"] = np.log1p(df[PRICE])
    for c in BOOLEAN_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df


def make_xy(df):
    """X — таблица признаков, y — log1p(price)."""
    data = add_features(df)
    return data.drop(columns=DROP_COLS, errors="ignore"), data[TARGET]


def make_preprocessor(num_cols=None, cat_cols=None):
    num_cols = num_cols if num_cols is not None else NUMERIC_COLS_ALL
    cat_cols = cat_cols if cat_cols is not None else CATEGORICAL_COLS
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
    ])
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])


def make_pipeline(model, num_cols=None, cat_cols=None):
    return Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols)),
        ("model", model),
    ])


def make_final_estimator():
    return HistGradientBoostingRegressor(random_state=RANDOM_STATE, **FINAL_MODEL_PARAMS)


def year_bins(df, q=10):
    """Бины года выпуска для стратификации при разбиении train/test."""
    data = add_features(df)
    return pd.qcut(data["production_year"], q=q, duplicates="drop", labels=False)
