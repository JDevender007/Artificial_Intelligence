# syntax=docker/dockerfile:1
#
# Serving image for PPE detection. CPU-only: the reported model runs at ~4 ms/image on a T4 but
# still well under a second on CPU, and the service is a review tool, not a live camera feed.
#
#   docker build -t ppe-safety:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" ppe-safety:local
#
# Weights are not baked in. Ultralytics checkpoints are 5-50 MB and come from a GPU training run;
# scripts/export_model.py copies one into ./artifacts with its export.json.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_WEIGHTS=/app/artifacts/model.pt

WORKDIR /app

# libgomp1 is required by the CPU torch build; opencv-python-headless does not need libGL.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir \
      torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-serve.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

COPY scripts ./scripts

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /app/artifacts \
 && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "ppedet.api:app", "--host", "0.0.0.0", "--port", "8000"]
