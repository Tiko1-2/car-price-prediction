"""Обработка новой порции данных одной командой:

    python src/process_batch.py data/incoming/batch_01.csv

Шаги: загрузка → проверки качества → ремонт и отбраковка записей → признаки →
прогноз модели → выявление аномальных цен → метрики, PSI и KPI → запись в SQLite.
Повторный запуск того же файла не дублирует результаты (идемпотентность).
Порция с блокирующим нарушением отклоняется и фиксируется в журнале (код возврата 2).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import storage
from src.features import PRICE, add_features
from src.metrics import euro_metrics
from src.monitoring import assess, compute_psi
from src.quality import QualityError, apply_rules

ANOMALY_SHARE = 0.20  # отклонение запрошенной цены от прогноза более чем на 20 % (F-06)


def batch_id_for(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def history(con, base_mape, n=2):
    """Метрики последних обработанных порций (для правила «две порции подряд»)."""
    rows = con.execute(
        "SELECT m.MAE, m.MAPE, (SELECT MAX(psi) FROM psi WHERE psi.batch_id=m.batch_id) "
        "FROM batch_metrics m JOIN runs r ON r.batch_id=m.batch_id "
        "WHERE r.status='done' ORDER BY r.processed_at DESC LIMIT ?", (n,))
    return [{"mae": r[0], "mape": r[1], "mape_growth": r[1] - base_mape, "max_psi": r[2] or 0.0}
            for r in rows.fetchall()]


def process(path, force=False, details=False):
    """Возвращает строку-отчёт; при details=True — словарь с метриками и замерами."""
    import psutil
    proc = psutil.Process()
    t_start = time.perf_counter()
    path = str(path)
    batch_id = batch_id_for(path)
    timings = {}

    current = storage.load_current(str(ROOT / "models"))
    con = storage.connect()
    if not force:
        status = storage.run_status(con, batch_id)
        if status == "done":
            con.close()
            return f"Порция {batch_id} уже обработана — пропуск (идемпотентность)"
        if status == "rejected":
            force = True

    t = time.perf_counter()
    raw = pd.read_csv(path)
    timings["load_s"] = time.perf_counter() - t

    try:
        t = time.perf_counter()
        clean, report = apply_rules(raw)
        timings["validate_s"] = time.perf_counter() - t
    except QualityError as exc:
        storage.log_run(con, batch_id, path, current["version"], "rejected", str(exc), n_rows=len(raw))
        con.close()
        raise

    t = time.perf_counter()
    data = add_features(clean)
    pipe = joblib.load(ROOT / current["model"])
    pred_log = pipe.predict(data)
    timings["predict_s"] = time.perf_counter() - t
    pred = np.expm1(pred_log)

    t = time.perf_counter()
    deviation = np.abs(data[PRICE].to_numpy() - pred) / data[PRICE].to_numpy()
    is_anomaly = deviation > ANOMALY_SHARE
    preds = pd.DataFrame({
        "row_id": np.arange(len(data)), "car_id": clean["id"].astype(str),
        "price_actual": data[PRICE].to_numpy(), "price_pred": pred,
        "deviation_pct": deviation * 100, "is_anomaly": is_anomaly})
    metrics = euro_metrics(data["log_price"].to_numpy(), pred_log)

    reference = joblib.load(ROOT / current["reference"])
    psi_rows = compute_psi(reference, data)
    psi_rows = [(batch_id, r["feature"], r["psi"], r["level"]) for r in psi_rows]

    rejected_share = 1 - len(clean) / max(len(raw), 1)
    kpis = {
        "1_MAE_euro": metrics["MAE"],
        "2_anomaly_share": float(is_anomaly.mean()),
        "4_rejected_share": float(rejected_share),
        "5_batch_rows": float(len(clean)),
    }
    by_make = (pd.DataFrame({"make": clean["make"].to_numpy(), "price": data[PRICE].to_numpy(),
                             "pred": pred, "abs_err": np.abs(data[PRICE].to_numpy() - pred)})
               .groupby("make").agg(n_ads=("price", "size"), mean_price=("price", "mean"),
                                    mean_pred=("pred", "mean"), mae=("abs_err", "mean"))
               .reset_index())

    level, triggered = assess(metrics, [{"psi": p[2], "level": p[3]} for p in psi_rows],
                               history(con, current["base_mape"]), current["base_mape"])

    t = time.perf_counter()
    storage.save_results(con, batch_id, current["version"], preds, metrics, psi_rows, kpis)
    con.execute("DELETE FROM price_by_make WHERE batch_id=?", (batch_id,))
    con.executemany("INSERT INTO price_by_make VALUES (?,?,?,?,?,?)",
                    [(batch_id, r.make, int(r.n_ads), r.mean_price, r.mean_pred, r.mae)
                     for r in by_make.itertuples()])
    con.commit()
    timings["save_s"] = time.perf_counter() - t
    duration = time.perf_counter() - t_start
    rss = proc.memory_info().rss / 1024 ** 2

    message = f"monitoring={level}" + (("; " + "; ".join(triggered)) if triggered else "")
    storage.log_run(con, batch_id, path, current["version"], "done", message,
                    n_rows=len(raw), n_rejected=int(rejected_share * len(raw)),
                    n_scored=len(clean), n_anomalies=int(is_anomaly.sum()),
                    duration_s=duration, max_rss_mb=rss)
    con.close()
    report = (f"{batch_id}: rows={len(raw)}, rejected={int(rejected_share * len(raw))}, "
              f"anomalies={int(is_anomaly.sum())}, MAE={metrics['MAE']:.0f}, "
              f"time={duration:.2f}s, max_rss={rss:.0f}MB, {message}")
    if not details:
        return report
    return {"report": report, "metrics": metrics, "timings": {k: round(v, 3) for k, v in timings.items()},
            "duration_s": duration, "max_rss_mb": rss, "n_rows": len(raw),
            "n_rejected": int(rejected_share * len(raw)), "n_anomalies": int(is_anomaly.sum()),
            "anomaly_share": float(is_anomaly.mean()), "psi": psi_rows, "level": level,
            "by_make": by_make, "preds": preds}


def main():
    ap = argparse.ArgumentParser(description="Обработка порции данных")
    ap.add_argument("path", help="CSV-файл порции, например data/incoming/batch_01.csv")
    ap.add_argument("--force", action="store_true", help="обработать повторно")
    args = ap.parse_args()
    try:
        print(process(args.path, args.force))
    except QualityError as exc:
        print(exc)
        sys.exit(2)


if __name__ == "__main__":
    main()
