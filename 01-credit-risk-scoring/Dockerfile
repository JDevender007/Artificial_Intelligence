# syntax=docker/dockerfile:1
#
# Serving image for the credit-default API.
#
#   docker build -t credit-default:local .
#   docker run --rm -p 8000:8000 credit-default:local
#
# The model artifact is NOT baked in. Build it inside the image so the pickled pipeline and
# the interpreter that unpickles it use the same library versions:
#
#   docker run --rm -v "$PWD/artifacts:/app/artifacts" credit-default:local \
#       python scripts/export_model.py
#
# (it downloads the 5 MB UCI file on first use into /app/data/raw, so mount that too if you
# want to avoid the download).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARTIFACT=/app/artifacts/model.joblib

WORKDIR /app

# libgomp1 is LightGBM's OpenMP runtime and is absent from the slim base.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

COPY configs ./configs
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/artifacts /app/data \
 && chown -R app:app /app
USER app

EXPOSE 8000

# Liveness only -- deliberately not /ready, so a container that cannot load its artifact is
# reported unhealthy instead of being restarted in a loop by an orchestrator.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "credit_default.api:app", "--host", "0.0.0.0", "--port", "8000"]
