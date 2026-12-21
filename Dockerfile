# Multi-stage slim image for the ANN serving API.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

FROM base AS deps
COPY requirements.txt requirements-dev.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

FROM base AS runtime
COPY --from=deps /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin
COPY pyproject.toml ./
COPY src ./src

RUN useradd -m appuser && mkdir -p /data/index /data/datasets && chown -R appuser /data /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "ann_vector_index.api:app", "--host", "0.0.0.0", "--port", "8000"]
