# syntax=docker/dockerfile:1
#
# Serving image for the guardrail sidecar. Torch-free by design: the agent's model is not served, only
# the code that runs around it, so the image is ~180 MB instead of the ~4 GB Qwen2.5-7B would need.
# The world (~40 KB of SQLite + text) is not baked in; mount it read-only, as docker-compose.yml does.
#
#   docker build -t guarded-tool-agent:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" guarded-tool-agent:local
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOOLAGENT_ARTIFACT=/app/artifacts

WORKDIR /app

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/artifacts \
 && chown -R app:app /app
USER app

EXPOSE 8000

# Liveness only: a missing volume must show up as "not ready", not as a dead container.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "toolagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
