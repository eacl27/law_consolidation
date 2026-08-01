# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.9.0 AS uv

FROM python:3.12-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE DATA_LICENSE.md THIRD_PARTY_NOTICES.md ./
COPY mv_law ./mv_law
COPY configs ./configs
COPY data ./data
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim AS runtime
RUN groupadd --system reviewer \
    && useradd --system --gid reviewer --create-home --home-dir /home/reviewer reviewer

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=builder --chown=reviewer:reviewer /app /app

USER reviewer
ENTRYPOINT ["mv-law"]
CMD ["--help"]
