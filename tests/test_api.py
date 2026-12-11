"""Тесты сервиса предсказания (FastAPI). Запуск из корня проекта:  pytest tests -v"""
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src import storage

client = TestClient(app)


def test_predict_returns_positive_price(car):
    r = client.post("/predict", json=car)
    assert r.status_code == 200
    body = r.json()
    assert body["currency"] == "EUR"
    assert 500 < body["price"] < 500_000
    assert body["model_version"].startswith("v")


def test_predict_with_actual_price_reports_deviation(car):
    body = client.post("/predict", json={**car, "price": 20_000}).json()
    assert body["deviation_pct"] is not None
    assert isinstance(body["is_anomaly"], bool)


def test_predict_rejects_negative_mileage_422(car):
    r = client.post("/predict", json={**car, "mileage_km": -10})
    assert r.status_code == 422
    assert "mileage_km" in r.text


def test_predict_rejects_future_registration_date_422(car):
    r = client.post("/predict", json={**car, "registration_date": "2030-01-01"})
    assert r.status_code == 422


def test_predict_rejects_missing_make_422(car):
    r = client.post("/predict", json={k: v for k, v in car.items() if k != "make"})
    assert r.status_code == 422
    assert "make" in r.text


def test_predict_rejects_empty_batch_422():
    assert client.post("/predict/batch", json={"cars": []}).status_code == 422


def test_predict_batch(car):
    cars = [{**car, "price": 20_000} for _ in range(5)]
    r = client.post("/predict/batch", json={"cars": cars})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 5 and len(body["predictions"]) == 5
    assert body["mae_euro"] is not None and body["mae_euro"] > 0


def test_same_car_gives_same_prediction(car):
    p1 = client.post("/predict", json=car).json()["price"]
    p2 = client.post("/predict", json=car).json()["price"]
    assert p1 == p2


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_metrics_returns_last_batch():
    con = storage.connect()
    storage.log_run(con, "data/incoming/batch_01.csv", "x.csv", "v_test", "done", "monitoring=ok")
    con.execute("INSERT INTO batch_metrics VALUES ('data/incoming/batch_01.csv','v_test',0.9,8000,15000,16)")
    con.commit(); con.close()
    body = client.get("/metrics").json()
    assert body["batch_id"] == "data/incoming/batch_01.csv"
    assert body["metrics"]["MAE"] == 8000 and body["monitoring_status"] == "ok"
