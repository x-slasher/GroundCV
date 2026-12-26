# GroundCV in a container (docs/SETUP.md, "Docker").
# Ollama and all models stay outside the image. Start it with compose.yaml (Linux) or
# compose.desktop.yaml (Docker Desktop on a Mac or Windows), not by hand:
# the app listens on 127.0.0.1 only, so a published port (docker run -p) cannot reach it.

FROM node:22-trixie-slim AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim-trixie AS python
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
RUN uv sync --frozen --no-dev

FROM python:3.13-slim-trixie
RUN apt-get update \
  && apt-get install -y --no-install-recommends libreoffice-writer \
    fonts-crosextra-carlito fonts-crosextra-caladea fonts-liberation fontconfig \
  && rm -rf /var/lib/apt/lists/* \
  && fc-cache -f \
  && useradd --uid 1000 --no-create-home --shell /usr/sbin/nologin groundcv \
  && install -d -o groundcv -g groundcv -m 700 /data
COPY --from=python /app/backend /app/backend
COPY --from=web /app/frontend/dist /app/frontend/dist
# The file system is read-only when it runs: only /data (kept) and /tmp (memory) are writable.
ENV PATH=/app/backend/.venv/bin:$PATH \
  PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
  HOME=/tmp GROUNDCV_HOME=/data
WORKDIR /app/backend
USER groundcv
CMD ["groundcv", "serve"]
