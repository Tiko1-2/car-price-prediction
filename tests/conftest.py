"""Общие настройки тестов: корень проекта в sys.path и отдельная база SQLite для тестов,
чтобы тесты не меняли рабочую базу db/app.db."""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# база задаётся на уровне модуля: тесты импортируются раньше, чем выполняются фикстуры,
# а путь к базе читается из APP_DB при импорте src.storage
TEST_DB = Path(tempfile.mkdtemp(prefix="timo_tests_")) / "test.db"
os.environ["APP_DB"] = str(TEST_DB)


@pytest.fixture(scope="session", autouse=True)
def test_db():
    yield TEST_DB


@pytest.fixture(scope="session")
def car():
    # реальный автомобиль из первой порции
    row = pd.read_csv(ROOT / "data" / "incoming" / "batch_01.csv").iloc[0]
    return {"make": row["make"], "model": row["model"], "registration_date": str(row["registration_date"]),
            "mileage_km": float(row["mileage_km"]), "power_kw": float(row["power_kw"]),
            "body_type": row["body_type"], "transmission": row["transmission"],
            "drive_train": row["drive_train"], "fuel_category": row["fuel_category"]}
