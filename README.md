# Прогнозирование рыночной стоимости автомобиля методами машинного обучения

Курсовая работа по дисциплине «Технологии и инструментарий машинного обучения» (РТУ МИРЭА).

Система по характеристикам подержанного автомобиля (набор AutoScout24) прогнозирует его рыночную цену,
обрабатывает новые порции объявлений, считает показатели качества и следит за деградацией модели.

## Состав

| Папка / файл | Назначение |
|---|---|
| `notebooks/split_data.ipynb` | разбиение исходного набора на начальную часть (60 %) и пять порций |
| `notebooks/eda_and_model_selection.ipynb` | разведочный анализ, признаки, сравнение моделей, оценивание, обработка порций, переобучение (объединяет и дополняет `eda_2_2.ipynb` и `model_selection.ipynb`) |
| `src/features.py` | признаки, целевая переменная, пайплайн предобработки |
| `src/metrics.py` | метрики в евро и процентах, PSI |
| `src/quality.py` | проверки качества данных порции |
| `src/storage.py` | журнал и результаты в SQLite (`db/app.db`) |
| `src/monitoring.py` | правило мониторинга и переобучения |
| `src/train.py` | обучение модели v1 и паспорт модели |
| `src/process_batch.py` | обработка порции одной командой |
| `src/process_all.py` | последовательная обработка всех порций |
| `src/retrain.py` | переобучение и замена модели по правилу |
| `src/rollback.py` | откат к сохранённой версии модели |
| `api/` | REST API (FastAPI): `/predict`, `/predict/batch`, `/metrics`, `/health` |
| `dashboard/app.py` | панель показателей (Streamlit) |
| `tests/` | тесты pytest (API, качество данных, мониторинг) |
| `dvc.yaml`, `params.yaml` | пайплайн DVC: train → process → test |
| `reports/` | `results.json`, рисунки, замер времени ответа API |

## Установка

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск по шагам (из корня проекта)

```bash
python notebooks/split_data.ipynb                                   # 1. разбиение данных (однократно)
jupyter nbconvert --to notebook --execute --inplace notebooks/eda_and_model_selection.ipynb   # 2. анализ и выбор модели
python src/train.py                                                 # 3. обучение v1, models/model_v1.* и models/current.json
python src/process_all.py                                          # 4. обработка всех порций data/incoming
python src/process_batch.py data/incoming/batch_01.csv              # 4а. обработка одной порции (идемпотентна)
python -m pytest tests -v                                           # 5. тесты
streamlit run dashboard/app.py                                     # 6. панель, http://localhost:8501
uvicorn api.app:app --port 8000                                    # 7. API, http://localhost:8000/docs
python scripts/measure_api.py                                       # 8. замер времени ответа API
python src/retrain.py --train-batches batch_01 batch_02 --control-batches batch_03 batch_04 batch_05
python src/rollback.py v1                                           # откат к версии v1
dvc repro                                                           # пайплайн целиком
```

## Сценарий обработки порции

`загрузка CSV → проверки качества → ремонт и отбраковка записей → признаки → прогноз →
аномальные цены → метрики, PSI, KPI → запись в SQLite → правило мониторинга`

Нарушения качества делятся на три уровня: блокирующие (нет обязательного столбца, повторяющийся или
пустой `id`) — порция отклоняется с кодом возврата 2; построчные (цена, пробег, дата регистрации,
мощность вне диапазона, пустые марка или модель) — запись исключается; исправимые (неизвестное топливо
или коробка передач) — заменяется допустимым значением. Повторные записи — предупреждение.

Правило мониторинга: уровень «переобучение», если MAE выше 11 000 евро в двух порциях подряд, либо
MAPE выросла более чем на 3 п.п. относительно базовой, либо PSI выше 0,25 у двух и более ключевых
признаков; единичное нарушение — уровень «внимание».

## Версионирование

Git хранит код и `params.yaml`; DVC связывает данные, модель и пайплайн (`dvc.yaml`), удалённое хранилище
задаётся в `.dvc/config`. Каждая версия модели — файл `models/model_vN.joblib`, эталон PSI
`models/reference_vN.joblib` и паспорт `models/model_vN.json`; указатель `models/current.json` определяет
действующую версию.
