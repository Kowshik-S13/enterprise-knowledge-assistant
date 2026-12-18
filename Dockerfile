# syntax=docker/dockerfile:1.7
# ── build stage: resolve the locked dependency set into a virtualenv ────────────
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra postgres --extra ui
COPY src ./src
# --no-editable: install the package itself into the venv. An editable install would point
# back at /app/src, which the runtime stage doesn't copy, so `import atlas` would fail.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra postgres --extra ui

# ── runtime stage: slim image, non-root user ───────────────────────────────────
FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 atlas
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=atlas data/docs ./data/docs
COPY --chown=atlas ui ./ui
RUN mkdir -p /app/state && chown atlas /app/state

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ATLAS_ENV=prod \
    ATLAS_LOG_JSON=true \
    ATLAS_SQLITE_PATH=/app/state/atlas.db

USER atlas
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["uvicorn", "atlas.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--timeout-graceful-shutdown", "30"]
