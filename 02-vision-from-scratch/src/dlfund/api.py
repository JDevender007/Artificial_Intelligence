"""HTTP service around the CIFAR-10 / MNIST classifier.

    uvicorn dlfund.api:app --port 8000

Images arrive as base64 in JSON rather than multipart, so a caller can batch eight of them in
one request and a log line stays a single JSON object. ``/health`` never touches the model;
``/ready`` does. That split is what stops a missing checkpoint from becoming a restart loop.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from dlfund import __version__
from dlfund.serving import (
    MAX_BATCH,
    ArtifactError,
    ImageClassifier,
    InputError,
    decode_image,
)

DEFAULT_ARTIFACT = Path(os.environ.get("MODEL_ARTIFACT", "artifacts/model.pt"))

logger = logging.getLogger("dlfund.api")


class JsonFormatter(logging.Formatter):
    """One JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in getattr(record, "fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: Annotated[list[str], Field(min_length=1, max_length=MAX_BATCH,
                                       description="base64-encoded PNG/JPEG, one per image")]
    top_k: Annotated[int, Field(ge=1, le=10)] = 3


class Candidate(BaseModel):
    label: str
    probability: float


class ImagePrediction(BaseModel):
    top: list[Candidate]


class PredictResponse(BaseModel):
    request_id: str
    model: str
    dataset: str
    model_version: str
    predictions: list[ImagePrediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str


def create_app(classifier: ImageClassifier | None = None,
               artifact_path: str | Path | None = None) -> FastAPI:
    """Build the app. Tests pass ``classifier`` to skip the filesystem."""
    path = Path(artifact_path) if artifact_path is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if classifier is None:
            try:
                app.state.model = ImageClassifier.load(path)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(path), "model_version": app.state.model.model_version}})
            except ArtifactError as exc:
                app.state.model = None
                app.state.load_error = str(exc)
                logger.error("artifact not loaded", extra={"fields": {
                    "path": str(path), "error": str(exc)}})
        yield

    app = FastAPI(
        title="vision-from-scratch",
        version=__version__,
        summary="Top-k image classification from a hand-written PyTorch model.",
        lifespan=lifespan,
    )
    app.state.model = classifier
    app.state.load_error = None if classifier is not None else ""

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        model = getattr(app.state, "model", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(model, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": duration_ms}})
        return response

    def require_model() -> ImageClassifier:
        model = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(
                status_code=503,
                detail=f"model not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}")
        return model

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__,
                              uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        model = require_model()
        return ReadyResponse(status="ready", model_version=model.model_version,
                             artifact_sha256=str(model.metadata.get("artifact_sha256", "")))

    @app.get("/model")
    def describe() -> dict[str, Any]:
        model = require_model()
        return {
            "model_version": model.model_version,
            "model": model.model_name,
            "dataset": model.dataset,
            "classes": model.classes,
            "input": {"size": model.img_size, "channels": model.in_channels},
            **model.metadata,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        body: PredictRequest,
        x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None,
    ) -> PredictResponse:
        model = require_model()
        try:
            images = [decode_image(payload) for payload in body.images]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            scored = model.predict(images, top_k=body.top_k)
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("scored", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(scored), "top_k": body.top_k,
            "labels": [row[0]["label"] for row in scored]}})
        return PredictResponse(
            request_id=x_request_id or "-",
            model=model.model_name,
            dataset=model.dataset,
            model_version=model.model_version,
            predictions=[ImagePrediction(top=[Candidate(**c) for c in row]) for row in scored],
        )

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
