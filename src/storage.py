"""Хранилище системы на SQLite: журнал запусков, прогнозы, метрики, PSI, KPI и реестр моделей."""
import json
import os
import sqlite3
from datetime import datetime, timezone

DEFAULT_DB = os.getenv("APP_DB", "db/app.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    batch_id TEXT PRIMARY KEY, source_path TEXT, model_version TEXT,
    processed_at TEXT, n_rows INTEGER, n_rejected INTEGER, n_scored INTEGER,
    n_anomalies INTEGER, duration_s REAL, max_rss_mb REAL, status TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS predictions (
    batch_id TEXT, row_id INTEGER, car_id TEXT, price_actual REAL, price_pred REAL,
    deviation_pct REAL, is_anomaly INTEGER, model_version TEXT);
CREATE INDEX IF NOT EXISTS ix_pred_batch ON predictions(batch_id);
CREATE TABLE IF NOT EXISTS batch_metrics (
    batch_id TEXT PRIMARY KEY, model_version TEXT, R2 REAL, MAE REAL, RMSE REAL, MAPE REAL);
CREATE TABLE IF NOT EXISTS psi (batch_id TEXT, feature TEXT, psi REAL, level TEXT);
CREATE TABLE IF NOT EXISTS kpi (batch_id TEXT, kpi TEXT, value REAL);
CREATE TABLE IF NOT EXISTS price_by_make (
    batch_id TEXT, make TEXT, n_ads INTEGER, mean_price REAL, mean_pred REAL, mae REAL);
CREATE TABLE IF NOT EXISTS models (
    version TEXT PRIMARY KEY, created_at TEXT, algorithm TEXT, params TEXT,
    train_rows INTEGER, cv_r2 REAL, val_metrics TEXT, path TEXT, note TEXT);
"""


def connect(path=DEFAULT_DB):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_status(con, batch_id):
    row = con.execute("SELECT status FROM runs WHERE batch_id=?", (batch_id,)).fetchone()
    return row[0] if row else None


def log_run(con, batch_id, source, version, status, message, **kw):
    con.execute(
        "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (batch_id, source, version, now_iso(), kw.get("n_rows", 0), kw.get("n_rejected", 0),
         kw.get("n_scored", 0), kw.get("n_anomalies", 0), kw.get("duration_s", 0.0),
         kw.get("max_rss_mb", 0.0), status, message))
    con.commit()


def save_results(con, batch_id, version, preds_df, metrics, psi_rows, kpis):
    """Прогнозы и показатели одной порции (одна транзакция)."""
    con.execute("DELETE FROM predictions WHERE batch_id=?", (batch_id,))
    con.executemany(
        "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)",
        [(batch_id, int(r.row_id), r.car_id, r.price_actual, r.price_pred,
          r.deviation_pct, int(r.is_anomaly), version)
         for r in preds_df.itertuples()])
    con.execute("INSERT OR REPLACE INTO batch_metrics VALUES (?,?,?,?,?,?)",
                (batch_id, version, metrics["R2"], metrics["MAE"],
                 metrics["RMSE"], metrics["MAPE"]))
    con.execute("DELETE FROM psi WHERE batch_id=?", (batch_id,))
    con.executemany("INSERT INTO psi VALUES (?,?,?,?)", psi_rows)
    con.execute("DELETE FROM kpi WHERE batch_id=?", (batch_id,))
    con.executemany("INSERT INTO kpi VALUES (?,?,?)",
                    [(batch_id, k, float(v)) for k, v in kpis.items()])
    con.commit()


def register_model(con, passport, path):
    con.execute("INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?,?,?)",
                (passport["version"], passport["created_at"], passport["algorithm"],
                 json.dumps(passport["params"]), passport["train_rows"],
                 passport["cv_r2"], json.dumps(passport["validation"]),
                 path, passport.get("note", "")))
    con.commit()


def load_current(models_dir="models"):
    with open(os.path.join(models_dir, "current.json"), encoding="utf-8") as f:
        return json.load(f)


def last_processed(con=None):
    """Время последней записи в журнале запусков — маркер обновления данных для панели."""
    own = con is None
    con = connect() if own else con
    row = con.execute("SELECT MAX(processed_at) FROM runs").fetchone()[0]
    if own:
        con.close()
    return row or ""
