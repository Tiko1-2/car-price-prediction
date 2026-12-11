"""Схемы запроса и ответа API (pydantic).

Незначимые ограничения описаны в полях: нарушение любого из них FastAPI
возвращает как ошибку 422 с указанием поля и причины.
"""
from datetime import date

from pydantic import BaseModel, Field


class CarRequest(BaseModel):
    """Описание автомобиля. Обязательны марка, модель, дата регистрации и пробег."""

    make: str = Field(min_length=1, examples=["BMW"])
    model: str = Field(min_length=1, examples=["320d"])
    registration_date: date = Field(description="дата первой регистрации, ГГГГ-ММ-ДД", examples=["2018-06-15"])
    mileage_km: float = Field(ge=0, le=500_000, examples=[120_000])
    power_kw: float | None = Field(default=None, ge=1, le=2000, examples=[140])
    body_type: str | None = None
    transmission: str | None = Field(default=None, examples=["Automatic"])
    drive_train: str | None = None
    fuel_category: str | None = Field(default=None, examples=["Diesel"])
    nr_seats: int | None = None
    nr_doors: int | None = None
    cylinders: int | None = None
    cylinders_volume_cc: int | None = None
    equipment_comfort_count: int | None = None
    equipment_entertainment_count: int | None = None
    equipment_extra_count: int | None = None
    equipment_safety_count: int | None = None
    has_particle_filter: bool = False
    is_used: bool = True
    is_new: bool = False
    is_preregistered: bool = False
    had_accident: bool = False
    has_full_service_history: bool = False
    is_rental: bool = False
    price: float | None = Field(default=None, ge=100, le=10_000_000,
                                 description="фактическая цена объявления; если задана, возвращается ошибка прогноза")


class CarBatchRequest(BaseModel):
    cars: list[CarRequest] = Field(min_length=1, max_length=10_000)


class CarPrediction(BaseModel):
    car_id: int
    price: float
    deviation_pct: float | None = None
    is_anomaly: bool | None = None


class CarResponse(BaseModel):
    price: float
    currency: str = "EUR"
    model_version: str
    deviation_pct: float | None = None
    is_anomaly: bool | None = None


class BatchResponse(BaseModel):
    count: int
    mean_price: float
    mae_euro: float | None = None
    model_version: str
    predictions: list[CarPrediction]


class MetricsResponse(BaseModel):
    batch_id: str
    model_version: str
    n_rows: int
    n_rejected: int
    n_anomalies: int
    metrics: dict
    monitoring_status: str
    message: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
