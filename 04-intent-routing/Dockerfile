# syntax=docker/dockerfile:1
#
# Serving image for the linear intent router. No torch, no transformers: the served model is
# TF-IDF + logistic regression.
#
#   docker build -t intent-routing:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" intent-routing:local
#
# The artifact is built on the host with `python scripts/export_model.py` (it reads data/raw/*.csv,
# which is gitignored) and mounted read-only. requirements-serve.txt pins scikit-learn to the same
# version, so the pickle's environment matches the one it was written in.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARTIFACT=/app/artifacts/model.joblib

WORKDIR /app

# scikit-learn/scipy wheels need libgomp at runtime.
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

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "textclf.api:app", "--host", "0.0.0.0", "--port", "8000"]
