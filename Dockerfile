# syntax=docker/dockerfile:1
# One image, two roles: `nightwing serve` (default) and `nightwing dashboard`.
# The local VLM stack (torch) is left out to keep it small; captions come from Ollama or a hosted model.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/nightwing
WORKDIR /src
# dependencies first, from the lockfile, so code changes do not reinstall them
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra api --extra ui --extra gemini --extra anthropic
COPY README.md LICENSE ./
COPY .streamlit .streamlit
COPY config config
COPY scenarios scenarios
COPY src src
RUN uv sync --frozen --no-dev --no-editable --extra api --extra ui --extra gemini --extra anthropic

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home nightwing && install -d -o nightwing -g nightwing /data
COPY --from=build /opt/nightwing /opt/nightwing
ENV PATH=/opt/nightwing/bin:$PATH NIGHTWING_HOME=/data NIGHTWING_LOG_FORMAT=json PYTHONUNBUFFERED=1
USER nightwing
WORKDIR /data
VOLUME /data
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"]
CMD ["nightwing", "serve", "--host", "0.0.0.0", "--db", "/data/data/live.db"]
