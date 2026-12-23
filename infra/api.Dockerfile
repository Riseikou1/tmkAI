FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY apps/api apps/api
COPY packages/core packages/core
COPY alembic.ini ./
COPY migrations migrations
ENV PYTHONPATH=/app/apps/api:/app/packages/core
ENV PATH="/app/.venv/bin:$PATH"
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn tmk_api.main:create_app --factory --host 0.0.0.0 --port 8000"]
