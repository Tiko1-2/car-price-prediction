"""Программный интерфейс системы (FastAPI + uvicorn).

Запуск из корня проекта:  uvicorn api.app:app --port 8000
Документация:             http://localhost:8000/docs

Методы:
    POST /predict        — прогноз цены одного автомобиля;
    POST /predict/batch  — прогноз по списку (до 10 000 записей);
    GET  /metrics        — метрики и статус мониторинга последней обработанной порции;
    GET  /health         — проверка работоспособности и версия действующей модели.
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import schemas
from src import storage
from src.features import add_features
from src.process_batch import ANOMALY_SHARE

app = FastAPI(
    title="AutoScout24 — прогноз рыночной стоимости автомобиля",
    description="REST API модели прогноза цены подержанного автомобиля по его характеристикам.",
    version="1.0")


class ModelService:
    """Действующая модель (версия берётся из models/current.json) и способ прогноза."""

    def __init__(self, models_dir=None):
        self.models_dir = Path(models_dir) if models_dir else ROOT / "models"
        self.current = storage.load_current(str(self.models_dir))
        self.pipe = joblib.load(self.current["model"])
        self.loaded_at = time.time()

    def predict(self, rows: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        # цена для прогноза не нужна: признаковое описание её не использует
        frame["price"] = pd.to_numeric(frame.get("price", 0), errors="coerce").fillna(0)
        data = add_features(frame)
        data["price_pred"] = pd.Series(np.expm1(self.pipe.predict(data)), index=data.index)
        return data


_service = None


def get_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service


def _decorate(pred: pd.DataFrame, actual: list[float | None]) -> pd.DataFrame:
    # отклонение в процентах считается только там, где известна фактическая цена
    price = np.array([np.nan if p is None else float(p) for p in actual], dtype=float)
    pred["deviation_pct"] = (pred["price_pred"].to_numpy() - price) / price * 100
    pred["is_anomaly"] = np.where(np.isnan(pred["deviation_pct"]), None,
                                 pred["deviation_pct"].abs() > ANOMALY_SHARE * 100)
    pred["deviation_pct"] = pred["deviation_pct"].round(2)
    return pred


def _payload(row: pd.Series, version) -> dict:
    out = {"price": round(float(row["price_pred"]), 2), "currency": "EUR", "model_version": version}
    for c in ("deviation_pct", "is_anomaly"):
        v = row[c]
        out[c] = None if pd.isna(v) else (bool(v) if c == "is_anomaly" else float(v))
    return out


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=schemas.HealthResponse, tags=["Служебные"])
def health(service: ModelService = Depends(get_service)):
    return {"status": "ok", "model_version": service.current["version"]}


@app.post("/predict", response_model=schemas.CarResponse, tags=["Прогноз"])
def predict(car: schemas.CarRequest, service: ModelService = Depends(get_service)):
    if car.registration_date.year > pd.Timestamp.now().year:
        raise HTTPException(422, f"registration_date: дата регистрации позже текущей ({car.registration_date})")
    res = _decorate(service.predict([car.model_dump()]), [car.price]).iloc[0]
    return _payload(res, service.current["version"])


@app.post("/predict/batch", response_model=schemas.BatchResponse, tags=["Прогноз"])
def predict_batch(batch: schemas.CarBatchRequest, service: ModelService = Depends(get_service)):
    future = [i for i, c in enumerate(batch.cars) if c.registration_date.year > pd.Timestamp.now().year]
    if future:
        raise HTTPException(422, f"cars.{future[0]}.registration_date: дата регистрации позже текущей")
    rows = [c.model_dump() for c in batch.cars]
    res = _decorate(service.predict(rows), [c.price for c in batch.cars])
    known = res["deviation_pct"].dropna().index
    mae = float((res.loc[known, "price"] - res.loc[known, "price_pred"]).abs().mean()) if len(known) else None
    return {"count": int(len(res)), "mean_price": round(float(res["price_pred"].mean()), 2),
            "mae_euro": None if mae is None else round(mae, 2),
            "model_version": service.current["version"],
            "predictions": [{"car_id": i, "price": round(float(r.price_pred), 2),
                             "deviation_pct": None if pd.isna(r.deviation_pct) else float(r.deviation_pct),
                             "is_anomaly": None if pd.isna(r.deviation_pct) else bool(r.is_anomaly)}
                            for i, r in enumerate(res.itertuples())]}


@app.get("/metrics", response_model=schemas.MetricsResponse, tags=["Мониторинг"])
def metrics():
    con = storage.connect()
    row = con.execute(
        "SELECT r.batch_id, r.model_version, r.n_rows, r.n_rejected, r.n_anomalies, r.status, r.message, "
        "m.R2, m.MAE, m.RMSE, m.MAPE FROM runs r LEFT JOIN batch_metrics m ON m.batch_id = r.batch_id "
        "WHERE r.status = 'done' ORDER BY r.processed_at DESC LIMIT 1").fetchone()
    con.close()
    if row is None:
        raise HTTPException(404, "Обработанных порций нет")
    keys = ["batch_id", "model_version", "n_rows", "n_rejected", "n_anomalies", "status", "message",
            "R2", "MAE", "RMSE", "MAPE"]
    rec = dict(zip(keys, row))
    return {"batch_id": rec["batch_id"], "model_version": rec["model_version"], "n_rows": rec["n_rows"],
            "n_rejected": rec["n_rejected"], "n_anomalies": rec["n_anomalies"],
            "metrics": {k: round(rec[k], 4) for k in ("R2", "MAE", "RMSE", "MAPE") if rec[k] is not None},
            "monitoring_status": (rec["message"] or "").split(";")[0].replace("monitoring=", ""),
            "message": rec["message"] or ""}
