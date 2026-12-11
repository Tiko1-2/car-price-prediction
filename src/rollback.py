"""Откат к ранее сохранённой версии модели.

    python src/rollback.py            — показать зарегистрированные версии;
    python src/rollback.py v1         — сделать v1 действующей.

Откат не переобучает модель: файл нужной версии уже лежит в models/, поэтому
меняется только указатель models/current.json. Команда идемпотентна.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import storage

MODELS = ROOT / "models"


def available():
    return sorted(p.stem.split("_")[1] for p in MODELS.glob("model_v*.json"))


def current_version():
    path = MODELS / "current.json"
    return json.load(open(path, encoding="utf-8"))["version"] if path.exists() else None


def rollback(version):
    """Делает version действующей. Возвращает описание результата."""
    passport_path = MODELS / f"model_{version}.json"
    if not passport_path.exists():
        raise ValueError(f"Версия {version} не найдена. Доступны: {', '.join(available())}")
    if current_version() == version:
        return f"Версия {version} уже действует — пропуск"
    passport = json.load(open(passport_path, encoding="utf-8"))
    with open(MODELS / "current.json", "w", encoding="utf-8") as f:
        json.dump({"version": version, "model": f"models/model_{version}.joblib",
                   "reference": f"models/reference_{version}.joblib",
                   "base_mape": round(passport["validation"]["MAPE"], 2)}, f, indent=2)
    print(f"Откат: действующая версия — {version}")
    return f"Откат выполнен, действует {version}"


def main():
    if len(sys.argv) != 2:
        print(f"Действует: {current_version()}. Доступны: {', '.join(available())}")
        return 0
    try:
        print(rollback(sys.argv[1]))
    except ValueError as exc:
        print(exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
