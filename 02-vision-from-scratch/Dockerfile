# syntax=docker/dockerfile:1
#
# Serving image for the image classifier. CPU-only on purpose: inference on 32x32 images does
# not need a GPU, and the CUDA wheels would add gigabytes.
#
#   docker build -t vision-from-scratch:local .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" vision-from-scratch:local
#
# The checkpoint is not baked in: training happens on a GPU (see configs/cifar10.yaml), so the
# bundle is built with scripts/export_model.py and mounted from ./artifacts.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARTIFACT=/app/artifacts/model.pt

WORKDIR /app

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

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "dlfund.api:app", "--host", "0.0.0.0", "--port", "8000"]
