# syntax=docker/dockerfile:1
#
# Serving image for the SARIMA load forecaster. No torch: the served model refits from the request
# history, so the image is ~250 MB instead of ~2 GB.
#
#   docker build -t load-forecasting:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" load-forecasting:local
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARTIFACT=/app/artifacts/model.joblib

WORKDIR /app

# scipy/statsmodels wheels need libgomp at runtime.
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

# A forecast takes ~2 s, so a liveness probe must not imply a model call; /health does not.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "tsforecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
