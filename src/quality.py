"""Проверки качества данных порции.

Каждая проверка возвращает словарь:
    name     — имя проверки,
    severity — уровень: blocking (порция отклоняется), row (запись исключается),
               repair (значение заменяется допустимым),
               warning (нарушение только фиксируется в отчёте);
    bad_rows — индексы записей, не прошедших проверку,
    bad_count / share — число и доля таких записей.
Правила соответствуют Таблице 2.2 курсовой работы.
"""
import pandas as pd

REQUIRED_COLUMNS = [
    "id", "price", "make", "model", "mileage_km", "registration_date",
    "power_kw", "fuel_category", "transmission",
]
ALLOWED_FUEL = {"Gasoline", "Diesel", "Electric/Gasoline", "Electric/Diesel",
                "Electric", "LPG", "CNG", "Ethanol", "Others", "Hydrogen"}
ALLOWED_TRANSMISSION = {"Manual", "Automatic", "Semi-automatic"}
CURRENT_YEAR = 2026

FIXABLE = {"fuel_category": "Others", "transmission": None}  # transmission -> мода


def _result(name, severity, bad_mask):
    """severity: blocking — порция не обрабатывается; row — запись исключается;
    warning — нарушение только фиксируется в отчёте."""
    bad = bad_mask.fillna(False).astype(bool)
    return {"name": name, "severity": severity, "blocking": severity == "blocking",
            "bad_rows": list(bad.index[bad]), "bad_count": int(bad.sum())}


def check_schema(df, columns=REQUIRED_COLUMNS):
    missing = [c for c in columns if c not in df.columns]
    ok = len(missing) == 0 and len(df) > 0
    return {"name": "schema", "severity": "blocking", "blocking": True, "missing": missing,
            "bad_rows": [], "bad_count": 0 if ok else 1, "share": 0.0 if ok else 1.0}


def check_id_unique(df):
    bad = df["id"].isna() | df["id"].duplicated(keep=False)
    return _result("id_unique", "blocking", bad)


def check_price_range(df, low=100, high=10_000_000):
    bad = ~pd.to_numeric(df["price"], errors="coerce").between(low, high)
    return _result("price_range", "row", bad)


def check_text_nonempty(df, cols=("make", "model")):
    bad = pd.Series(False, index=df.index)
    for c in cols:
        bad |= df[c].isna() | (df[c].astype(str).str.strip() == "")
    return _result("make_model_nonempty", "row", bad)


def check_mileage_range(df, low=0, high=500_000):
    bad = ~pd.to_numeric(df["mileage_km"], errors="coerce").between(low, high)
    return _result("mileage_range", "row", bad)


def check_registration_date(df):
    year = pd.to_datetime(df["registration_date"], errors="coerce").dt.year
    bad = year.isna() | ~year.between(1950, CURRENT_YEAR)
    return _result("registration_date_range", "row", bad)


def check_power_range(df, low=1, high=2000):
    bad = ~pd.to_numeric(df["power_kw"], errors="coerce").between(low, high)
    return _result("power_range", "row", bad)


def check_fuel_category(df):
    bad = ~df["fuel_category"].isin(ALLOWED_FUEL)
    return _result("fuel_category_allowed", "repair", bad)


def check_transmission(df):
    bad = ~df["transmission"].isin(ALLOWED_TRANSMISSION)
    return _result("transmission_allowed", "repair", bad)


def check_duplicates(df):
    subset = [c for c in df.columns if c != "id"]
    bad = df.duplicated(subset=subset, keep=False)
    return _result("full_duplicates", "warning", bad)


CHECKS = [
    check_schema, check_id_unique, check_price_range, check_text_nonempty,
    check_mileage_range, check_registration_date, check_power_range,
    check_fuel_category, check_transmission, check_duplicates,
]
ROW_CHECKS = [check_price_range, check_text_nonempty, check_mileage_range,
              check_registration_date, check_power_range]


class QualityError(Exception):
    """Нарушение, блокирующее обработку порции."""


def schema_error(df):
    """Текст блокирующей ошибки схемы (нет обязательных столбцов или записей) или None."""
    res = check_schema(df)
    return None if res["bad_count"] == 0 else f"Порция отклонена: schema, отсутствуют столбцы {res['missing']}"


def validate(df):
    """Запускает все проверки. Возвращает (отчёт, маска валидных записей).

    В маску валидности попадают только записи, нарушившие правило уровня row;
    предупреждения (например, полные дубликаты) не исключают записи.
    При нарушении схемы остальные проверки не запускаются: столбцов может не быть."""
    report = [check_schema(df)]
    if report[0]["bad_count"] == 0:
        report += [c(df) for c in CHECKS[1:]]
    for r in report:
        r["share"] = round(r["bad_count"] / max(len(df), 1), 4)
    bad_idx = set()
    for r in report:
        if r["severity"] == "row":
            bad_idx.update(r["bad_rows"])
    valid = pd.Series(~df.index.isin(bad_idx), index=df.index)
    return report, valid


def repair(df):
    """Исправимые нарушения: неизвестное топливо -> «Others», КПП -> мода."""
    df = df.copy()
    bad_fuel = ~df["fuel_category"].isin(ALLOWED_FUEL)
    df.loc[bad_fuel, "fuel_category"] = "Others"
    bad_tr = ~df["transmission"].isin(ALLOWED_TRANSMISSION)
    if bad_tr.any():
        mode = df.loc[~bad_tr, "transmission"].mode()
        df.loc[bad_tr, "transmission"] = mode.iloc[0] if len(mode) else "Automatic"
    return df


def apply_rules(df):
    """Полный цикл: проверки, отбраковка, исправление. Блокирующее нарушение — исключение."""
    report, valid = validate(df)
    blocking = [r["name"] for r in report if r["blocking"] and r["bad_count"] > 0]
    if blocking:
        raise QualityError(f"Порция отклонена: {', '.join(blocking)}")
    return repair(df.loc[valid]), report
