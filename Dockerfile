# syntax=docker/dockerfile:1

# Both stages must use the same image: the virtualenv links to this image's Python.
ARG PYTHON_IMAGE=python:3.13-slim-trixie

# ---- Build stage: install the locked dependencies into /app/.venv ----
FROM ${PYTHON_IMAGE} AS builder

# Same uv version as the local one that maintains uv.lock; upgrade them together.
COPY --from=ghcr.io/astral-sh/uv:0.8.3 /uv /bin/uv

# Precompile bytecode (the runtime user can't write __pycache__), copy files out of the cache
# mount instead of hard-linking them, and use the image's Python instead of downloading one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Only the lock file and pyproject.toml are mounted, so this layer is reused until dependencies change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# ---- Runtime stage: Python, the virtualenv and the app, without uv ----
FROM ${PYTHON_IMAGE}

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 10001 appuser \
 && useradd --uid 10001 --gid appuser --create-home appuser

WORKDIR /app

# Everything stays owned by root, so the app can read its code and data but not change them.
COPY --from=builder /app/.venv ./.venv
COPY app ./app
COPY rails ./rails
# Seed data read at startup (app/db.py). data/docs is left out: only the ingest command reads the
# PDFs, and it can run from the host or in this image with the folder mounted.
COPY data/customers.json data/orders.json ./data/

USER appuser

EXPOSE 8000

# Settings come from environment variables (docker run --env-file, or the host's dashboard);
# .env is never copied into the image. Hosts such as Render set PORT; otherwise 8000.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
