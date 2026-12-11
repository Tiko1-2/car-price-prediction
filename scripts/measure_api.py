"""Замер времени ответа API (проверка требования N-07: не более 200 мс).

    python scripts/measure_api.py

Запускает сервис на порту 8011, отправляет запросы к /predict и /predict/batch,
фиксирует перцентили времени ответа и записывает результат в reports/api_timing.json.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PORT = 8011
N_SINGLE, N_BATCH, BATCH_SIZE = 200, 20, 100


def wait_ready(client):
    for _ in range(100):
        try:
            if client.get(f"http://127.0.0.1:{PORT}/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("сервис не запустился")


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))]


def main():
    raw = pd.read_csv(ROOT / "data" / "incoming" / "batch_01.csv")
    cols = ["make", "model", "registration_date", "mileage_km", "power_kw", "body_type",
            "transmission", "drive_train", "fuel_category"]
    cars = json.loads(raw[cols].head(BATCH_SIZE).to_json(orient="records"))
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.app:app", "--port", str(PORT), "--log-level", "warning"],
        cwd=ROOT)
    result = {}
    try:
        with httpx.Client() as client:
            wait_ready(client)
            for _ in range(10):                      # прогрев: загрузка модели и первый прогноз
                client.post(f"http://127.0.0.1:{PORT}/predict", json=cars[0])
            single = [client.post(f"http://127.0.0.1:{PORT}/predict", json=cars[i % BATCH_SIZE]).elapsed.total_seconds() * 1000
                      for i in range(N_SINGLE)]
            batch = [client.post(f"http://127.0.0.1:{PORT}/predict/batch", json={"cars": cars}).elapsed.total_seconds() * 1000
                     for _ in range(N_BATCH)]
        result = {
            "single": {"n": N_SINGLE, "mean_ms": statistics.mean(single), "p50_ms": pct(single, 50),
                       "p95_ms": pct(single, 95), "p99_ms": pct(single, 99), "max_ms": max(single)},
            "batch": {"n": N_BATCH, "batch_size": BATCH_SIZE, "mean_ms": statistics.mean(batch),
                      "p95_ms": pct(batch, 95), "max_ms": max(batch)},
            "limit_ms": 200,
        }
        result["single"]["within_200ms"] = pct(single, 95) <= 200
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "api_timing.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    s, b = result["single"], result["batch"]
    print(f"/predict: {s['n']} запросов, среднее {s['mean_ms']:.1f} мс, p50 {s['p50_ms']:.1f}, "
          f"p95 {s['p95_ms']:.1f}, p99 {s['p99_ms']:.1f}, максимум {s['max_ms']:.1f} мс")
    print(f"/predict/batch ({b['batch_size']} записей): среднее {b['mean_ms']:.0f} мс, максимум {b['max_ms']:.0f} мс")
    print("Норматив не более 200 мс: " + ("выполнен" if s["within_200ms"] else "не выполнен"))


if __name__ == "__main__":
    main()
