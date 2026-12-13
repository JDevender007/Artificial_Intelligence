# syntax=docker/dockerfile:1
#
# Serving image for the two-tower recommender. torch is installed from the CPU index: the CUDA
# wheels are ~10x larger and the API never needs a GPU (one dot product over 3,883 items).
#
#   docker build -t movierec:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts/serve:/app/artifacts/serve" movierec:local
#
# The artifact is not in the image: it is built on the host by scripts/export_model.py (it needs the
# MovieLens download and ~90 s of training) and mounted read-only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MOVIEREC_SERVE_DIR=/app/artifacts/serve

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/artifacts/serve \
 && chown -R app:app /app
USER app

EXPOSE 8000

# /health is liveness: it does not touch the artifact, so a missing volume cannot fail the probe and
# hide the real error. Readiness is /ready.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "movierec.service:app", "--host", "0.0.0.0", "--port", "8000"]
