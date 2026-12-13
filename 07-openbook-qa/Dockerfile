# syntax=docker/dockerfile:1
#
# Serving image for the open-book QA retriever. Torch-free: BM25 + a template reader, so the image is
# ~250 MB instead of the ~3 GB a Qwen2.5-1.5B reader would need. The artifact (~1.5 MB of JSON) is not
# baked in; mount it read-only, as docker-compose.yml does.
#
#   docker build -t openbook-qa:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" openbook-qa:local
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAGQA_ARTIFACT=/app/artifacts

WORKDIR /app

# scipy's sparse wheels need libgomp; the rest is stdlib.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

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

# Liveness only: retrieval is sub-millisecond but the artifact may legitimately be absent, and a
# missing volume must show up as "not ready", not as a dead container.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "ragqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
