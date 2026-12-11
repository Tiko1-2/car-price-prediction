"""Переобучение модели по данным начальной части и обработанных порций.

    python src/retrain.py --train-batches batch_01 batch_02 --control-batches batch_03 batch_04 batch_05

Кандидат обучается на обучающей части initial_60 и записях порций --train-batches.
Качество сравнивается с действующей моделью на порциях --control-batches, которые
кандидат не видел. Решение о замене принимает правило:
    R² кандидата не ниже более чем на 0,005; MAE выше не более чем на 1 %;
    разрыв «обучение − контроль» вырос не более чем на 0,005.
При выполнении всех условий кандидат становится действующей версией (v2, v3, ...),
иначе только регистрируется. Откат: python src/rollback.py v1.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import storage
from src import features as F
from src.features import RANDOM_STATE, make_pipeline, make_xy, year_bins
from src.metrics import euro_metrics
from src.quality import apply_rules
from src.train import save_model

R2_TOL, MAE_TOL, GAP_TOL = 0.005, 0.01, 0.005


def next_version():
    nums = [int(p.stem.split("_")[1][1:]) for p in (ROOT / "models").glob("model_v*.json")]
    return f"v{max(nums, default=0) + 1}"


def load_batches(names):
    frames = [apply_rules(pd.read_csv(ROOT / "data" / "incoming" / f"{n}.csv"))[0] for n in names]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="Переобучение и замена модели")
    ap.add_argument("--train-batches", nargs="+", required=True, help="порции для обучения кандидата")
    ap.add_argument("--control-batches", nargs="+", required=True, help="порции для сравнения с действующей моделью")
    args = ap.parse_args()
    if set(args.train_batches) & set(args.control_batches):
        ap.error("порции обучения и контроля не должны пересекаться")

    current = storage.load_current(str(ROOT / "models"))
    old = joblib.load(ROOT / current["model"])
    raw = pd.read_csv(ROOT / "data" / "raw" / "initial_60.csv")
    X, y = make_xy(raw)
    X_tr = X.loc[train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=year_bins(raw))[0].index]
    base = raw.loc[X_tr.index]
    train_df = pd.concat([base, load_batches(args.train_batches)], ignore_index=True)
    Xc, yc = make_xy(train_df)
    cand = make_pipeline(F.make_final_estimator()).fit(Xc, yc)

    control = load_batches(args.control_batches)
    Xh, yh = make_xy(control)
    m_old, m_new = euro_metrics(yh.to_numpy(), old.predict(Xh)), euro_metrics(yh.to_numpy(), cand.predict(Xh))
    Xb, yb = make_xy(base)                                       # обучающий блок действующей модели
    gap_old = r2_score(yb, old.predict(Xb)) - m_old["R2"]
    gap_new = r2_score(yc, cand.predict(Xc)) - m_new["R2"]
    checks = {"R2": m_new["R2"] >= m_old["R2"] - R2_TOL, "MAE": m_new["MAE"] <= m_old["MAE"] * (1 + MAE_TOL),
              "gap": gap_new <= gap_old + GAP_TOL}
    replace = all(checks.values())
    for k, ok in checks.items():
        print(f"{k}: {'выполнено' if ok else 'не выполнено'}")
    print(f"Контроль {', '.join(args.control_batches)}: v={current['version']} "
          f"R2 {m_old['R2']:.3f} MAE {m_old['MAE']:.0f} -> R2 {m_new['R2']:.3f} MAE {m_new['MAE']:.0f}")
    print("РЕШЕНИЕ: " + ("кандидат заменяет действующую модель" if replace else "кандидат отклонён"))

    version = next_version()
    passport = json.load(open(ROOT / "models" / f"model_{current['version']}.json", encoding="utf-8"))
    passport.update({"version": version, "created_at": storage.now_iso(), "train_rows": int(len(Xc)),
                     "test_rows": 0, "data": f"initial_60 (train) + {', '.join(args.train_batches)}",
                     "validation": {k: round(v, 4) for k, v in m_new.items()},
                     "note": f"контроль: {', '.join(args.control_batches)}; замена: {replace}",
                     "activated": replace})
    save_model(version, cand, train_df, passport, activate=replace)
    print(f"Сохранено: models/model_{version}.joblib; действует {current['version'] if not replace else version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
