"""Тесты проверок качества данных, метрик и правил мониторинга."""
import numpy as np
import pandas as pd
import pytest

from src import monitoring
from src.metrics import euro_metrics, psi_numeric
from src.quality import QualityError, apply_rules


@pytest.fixture
def good():
    return pd.DataFrame({
        "id": [1, 2, 3, 4], "price": [10_000, 20_000, 30_000, 40_000],
        "make": ["BMW", "Audi", "VW", "Ford"], "model": ["a", "b", "c", "d"],
        "mileage_km": [10_000, 50_000, 100_000, 150_000],
        "registration_date": ["2018-01-10", "2019-05-20", "2020-03-15", "2021-09-01"],
        "power_kw": [100, 120, 90, 80], "fuel_category": ["Gasoline", "Diesel", "Others", "Electric"],
        "transmission": ["Manual", "Automatic", "Manual", "Semi-automatic"]})


def test_good_batch_passes_unchanged(good):
    clean, report = apply_rules(good)
    assert len(clean) == 4
    assert not any(r["bad_count"] for r in report)


def test_duplicate_id_blocks_batch(good):
    bad = good.copy(); bad.loc[1, "id"] = 1
    with pytest.raises(QualityError):
        apply_rules(bad)


def test_missing_id_blocks_batch(good):
    bad = good.copy(); bad.loc[1, "id"] = None
    with pytest.raises(QualityError):
        apply_rules(bad)


def test_missing_column_blocks_batch(good):
    with pytest.raises(QualityError):
        apply_rules(good.drop(columns="price"))


def test_row_rules_exclude_rows_only(good):
    bad = good.copy()
    bad.loc[0, "price"] = -100        # вне диапазона
    bad.loc[2, "mileage_km"] = 600_000
    clean, report = apply_rules(bad)
    assert len(clean) == 2
    assert clean["id"].tolist() == [2, 4]


def test_unknown_fuel_and_transmission_are_repaired(good):
    bad = good.copy()
    bad.loc[0, "fuel_category"] = "Steam"
    bad.loc[1, "transmission"] = "Robot"
    clean, _ = apply_rules(bad)
    assert clean.loc[0, "fuel_category"] == "Others"
    assert clean.loc[1, "transmission"] == "Manual"


def test_future_registration_date_is_excluded(good):
    bad = good.copy(); bad.loc[0, "registration_date"] = "2030-01-01"
    clean, _ = apply_rules(bad)
    assert 1 not in clean["id"].tolist()


def test_euro_metrics_match_direct_calculation():
    y = np.log1p([10_000, 20_000, 30_000])
    p = np.log1p([11_000, 18_000, 31_000])
    m = euro_metrics(y, p)
    assert m["MAE"] == pytest.approx(np.mean([1000, 2000, 1000]))
    assert m["RMSE"] == pytest.approx(np.sqrt(np.mean([1000 ** 2, 2000 ** 2, 1000 ** 2])))
    assert m["MAPE"] == pytest.approx(np.mean([10, 10, 100 / 30]), rel=1e-3)


def test_psi_is_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(100, 10, 5000)
    assert psi_numeric(x, x) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(100, 10, 5000)
    assert psi_numeric(x, x + 30) > 0.25


def test_assess_ok_below_limits():
    m = {"MAE": 8_000.0, "MAPE": 16.0}
    level, rules = monitoring.assess(m, [], [], base_mape=16.0)
    assert level == "ok" and not rules


def test_assess_attention_on_single_violation():
    m = {"MAE": 12_000.0, "MAPE": 16.0}
    level, rules = monitoring.assess(m, [], [], base_mape=16.0)
    assert level == "attention" and rules


def test_assess_retrain_after_two_consecutive_bad_batches():
    m = {"MAE": 12_000.0, "MAPE": 16.0}
    hist = [{"mae": 12_000.0, "mape": 16.0, "mape_growth": 0.0, "max_psi": 0.05}] * 2
    level, rules = monitoring.assess(m, [], hist, base_mape=16.0)
    assert level == "retrain" and rules


def test_assess_retrain_on_significant_psi():
    m = {"MAE": 8_000.0, "MAPE": 16.0}
    psi = [{"psi": 0.4, "level": "significant"}, {"psi": 0.3, "level": "significant"}]
    level, _ = monitoring.assess(m, psi, [], base_mape=16.0)
    assert level == "retrain"
