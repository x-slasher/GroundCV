# GroundCV in a container (docs/SETUP.md).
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

FROM python:3.13-slim-trixie AS system
RUN apt-get update \
  && apt-get install -y --no-install-recommends libreoffice-writer \
    fonts-crosextra-carlito fonts-crosextra-caladea fonts-liberation fontconfig \
  && rm -rf /var/lib/apt/lists/* \
  && fc-cache -f

# For changing GroundCV (service "dev" in compose.yaml): the same LibreOffice and fonts, plus the
# tools. The project folder is shared at /work/groundcv when it runs; packages stay outside it, so
# they never mix with packages installed on the computer.
FROM system AS dev
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
COPY --from=web /usr/local/bin/node /usr/local/bin/node
COPY --from=web /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
  && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
  && install -d -m 1777 /data
WORKDIR /work
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund && rm package.json package-lock.json
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /work/groundcv/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN mkdir core conversation api mcp_server \
  && uv sync --frozen --no-cache --extra mcp --extra optimize
# From here on "uv run" uses these packages as they are.
ENV UV_NO_SYNC=1 NPM_CONFIG_UPDATE_NOTIFIER=false PATH=/opt/venv/bin:$PATH \
  PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/work/groundcv/backend HOME=/data
CMD ["python", "scripts/dev_server.py"]

FROM system
RUN useradd --uid 1000 --no-create-home --shell /usr/sbin/nologin groundcv \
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
