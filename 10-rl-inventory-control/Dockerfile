# syntax=docker/dockerfile:1
#
# Serving image for the tuned inventory policies. Torch-free by design: the RL agents are not served (their
# weights were never committed), only the tuned heuristics that tied/beats them, so the image stays in the
# hundreds of MB instead of the multi-GB a torch + SB3 stack would need. The artifact (~5 KB of JSON) is
# not baked in; mount it read-only, as docker-compose.yml does.
#
#   docker build -t inventory-policy:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" inventory-policy:local
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RLINV_ARTIFACT=/app/artifacts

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

CMD ["uvicorn", "rlinv.api:app", "--host", "0.0.0.0", "--port", "8000"]
