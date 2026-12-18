FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLOPS_SEED=42

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY config.yaml .
COPY data/sample.csv ./data/sample.csv

EXPOSE 8000

CMD ["python", "src/serve.py", "--model", "models/manifest.json"]