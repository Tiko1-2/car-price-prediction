"""Панель ключевых показателей системы (Streamlit).

Запуск из корня проекта:  streamlit run dashboard/app.py
Адрес:                     http://localhost:8501

Панель только читает результаты из SQLite (db/app.db) и паспорт модели
и не запускает обработку данных: расчёт отделён от отображения.
"""
import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import storage  # noqa: E402
from src.monitoring import MAE_LIMIT  # noqa: E402

STATUS_COLORS = {"ok": "#55A868", "attention": "#CCB974", "retrain": "#C44E52"}
KPI_NAMES = {"1_MAE_euro": "MAE, евро", "2_anomaly_share": "Доля аномальных цен",
             "4_rejected_share": "Доля записей, не прошедших проверку", "5_batch_rows": "Объём порции"}


@st.cache_data(ttl=30)
def load(marker):
    """Читает результаты из SQLite; кэш сбрасывается, когда в журнале появляется новая запись."""
    con = storage.connect()
    runs = pd.read_sql("SELECT * FROM runs WHERE status = 'done' ORDER BY processed_at", con)
    metrics = pd.read_sql("SELECT * FROM batch_metrics", con)
    psi = pd.read_sql("SELECT * FROM psi", con)
    kpi = pd.read_sql("SELECT * FROM kpi", con)
    by_make = pd.read_sql("SELECT * FROM price_by_make", con)
    models = pd.read_sql("SELECT * FROM models", con)
    con.close()
    for d in (runs, metrics, psi, kpi, by_make):
        if len(d):
            d["порция"] = d["batch_id"].map(lambda s: Path(s).stem)
    return runs, metrics, psi, kpi, by_make, models


def space(x):
    """Число с пробелом между разрядами."""
    return f"{x:,.0f}".replace(",", " ")


st.set_page_config(page_title="AutoScout24 — панель показателей", layout="wide")
st.title("Прогноз рыночной стоимости автомобиля: панель показателей")

current = storage.load_current(str(ROOT / "models"))
passport = json.load(open(ROOT / current["model"].replace(".joblib", ".json"), encoding="utf-8"))
runs, metrics, psi, kpi, by_make, models = load(current["version"] + storage.last_processed())

st.caption(f"Действующая модель: **{current['version']}** ({passport['algorithm']}), "
           f"обучена на {space(passport['train_rows'])} записях; целевая переменная — {passport['target']}; "
           f"MAPE на отложенной выборке {passport['validation']['MAPE']:.1f} %.")

if runs.empty:
    st.info("Обработанных порций пока нет. Запустите: python src/process_batch.py data/incoming/batch_01.csv")
    st.stop()

last = runs.iloc[-1]
lm = metrics[metrics["batch_id"] == last["batch_id"]].iloc[0]
status = last["message"].replace("monitoring=", "").split(";")[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE на последней порции, евро", space(lm["MAE"]),
          delta=None if lm["MAE"] <= MAE_LIMIT else f"выше порога {space(MAE_LIMIT)}")
c2.metric("Доля аномальных цен, %", f"{100 * last['n_anomalies'] / max(last['n_scored'], 1):.1f}")
c3.metric("Доля записей, не прошедших проверку, %", f"{100 * last['n_rejected'] / max(last['n_rows'], 1):.2f}")
c4.metric("Объём последней порции, записей", space(last["n_rows"]))
st.markdown(f"**Статус мониторинга:** `{status}` — {last['message'].split('; ', 1)[1] if '; ' in last['message'] else 'нарушений нет'}")

left, right = st.columns([3, 2])
with left:
    m = metrics.merge(runs[["batch_id", "message"]], on="batch_id")
    m["статус"] = m["message"].str.replace("monitoring=", "", regex=False).str.split(";").str[0]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
    ax.bar(m["порция"], m["MAE"], color=m["статус"].map(STATUS_COLORS))
    ax.axhline(MAE_LIMIT, color="#C44E52", linestyle="--", label=f"порог {space(MAE_LIMIT)} евро")
    ax.set_ylabel("MAE, евро"); ax.set_xlabel("")
    ax.set_title("Ошибка модели по обработанным порциям"); ax.legend(fontsize=8)
    for i, v in enumerate(m["MAE"]):
        ax.text(i, v, space(v), ha="center", va="bottom", fontsize=8)
    st.pyplot(fig)
with right:
    p = psi.pivot_table(index="feature", columns="порция", values="psi")
    p = p.reindex(p.max(axis=1).sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
    im = ax.imshow(p.to_numpy(), cmap="Reds", vmin=0, vmax=max(0.5, float(p.max().max())), aspect="auto")
    ax.set_xticks(range(p.shape[1])); ax.set_xticklabels(p.columns, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(p.shape[0])); ax.set_yticklabels(p.index, fontsize=8)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=.8, label="PSI")
    ax.set_title("PSI ключевых признаков", fontsize=10)
    st.pyplot(fig)
    st.caption("Меньше 0,1 — сдвига нет; от 0,1 до 0,25 — умеренный сдвиг; выше 0,25 — существенный сдвиг.")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Ключевые показатели по порциям")
    k = kpi.pivot_table(index="порция", columns="kpi", values="value")
    k.columns = [KPI_NAMES[c] for c in k.columns]
    for c in k.columns:
        if c != "MAE, евро":
            k[c] = k[c] * 100
    k.columns = [c if "Доля" not in c else c + ", %" for c in k.columns]
    st.dataframe(k.sort_index().round(2), use_container_width=True)
with col_b:
    st.subheader("Средняя цена по маркам")
    batches = sorted(by_make["порция"].unique())
    sel = st.selectbox("Порция", batches, index=len(batches) - 1)
    bm = by_make[by_make["порция"] == sel].sort_values("n_ads", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax.barh(bm["make"], bm["mean_price"], color="#2E5C8A")
    ax.set_xlabel("Средняя цена объявления, евро"); ax.set_ylabel("")
    ax.set_title(sel, fontsize=10)
    st.pyplot(fig)

st.subheader("Зарегистрированные версии моделей")
show = models[["version", "created_at", "algorithm", "train_rows", "cv_r2"]].rename(
    columns={"version": "версия", "created_at": "создана", "algorithm": "алгоритм",
             "train_rows": "записей при обучении", "cv_r2": "CV R²"})
st.dataframe(show, use_container_width=True, hide_index=True)
st.caption("Показатели рассчитывает команда python src/process_batch.py <файл порции>; панель их только отображает.")
