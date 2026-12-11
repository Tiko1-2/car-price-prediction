# Образ сервиса предсказания. Сборка из корня проекта:
#   docker build -t car-price-api .
#   docker run --rm -p 8000:8000 -v "$(pwd)/models:/app/models" -v "$(pwd)/db:/app/db" car-price-api
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# зависимости только для сервиса (обучение моделей в образ не входит)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY api ./api
COPY models ./models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.open('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
