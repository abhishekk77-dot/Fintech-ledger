# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_DEV=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv binary cleanly
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Install dependencies first for Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source, configs, migrations, and dashboard
COPY configs/ configs/
COPY migrations/ migrations/
COPY alembic.ini ./
COPY src/ src/
COPY app/ app/
COPY data/models/ data/models/
RUN uv sync --frozen --no-dev

# Run as non-root user for production container hygiene
RUN useradd --create-home --uid 10001 fintech && chown -R fintech:fintech /app
USER fintech

EXPOSE 8000 8501

CMD ["uv", "run", "uvicorn", "fintech_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
