"""HTTP service around PPE detection + compliance.

    uvicorn ppedet.api:app --port 8000

The response carries the same disclaimer as the Gradio demo on every call. That is not
decoration: a detector that outputs "non_compliant" invites disciplinary use, and the API
says on the wire that a human must review it.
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

from ppedet import __version__
from ppedet.serving import DISCLAIMER, ArtifactError, InputError, PPEDetector, decode_image

MAX_BATCH = 4
DEFAULT_WEIGHTS = Path(os.environ.get("MODEL_WEIGHTS", "artifacts/model.pt"))

logger = logging.getLogger("ppedet.api")


class JsonFormatter(logging.Formatter):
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
                                       description="base64-encoded PNG/JPEG site photos")]
    conf: Annotated[float, Field(gt=0.0, lt=1.0)] | None = None


class DetectionRow(BaseModel):
    box: list[float]
    label: str
    score: float


class PersonRow(BaseModel):
    person_index: int
    items: dict[str, str]
    overall: Literal["compliant", "non_compliant", "unknown"]


class ImageAnalysis(BaseModel):
    width: int
    height: int
    conf: float
    detections: list[DetectionRow]
    counts: dict[str, int]
    people: list[PersonRow]
    disclaimer: str


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: list[ImageAnalysis]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    weights_sha256: str


def create_app(detector: PPEDetector | None = None,
               weights_path: str | Path | None = None) -> FastAPI:
    path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if detector is None:
            try:
                app.state.detector = PPEDetector.load(path)
                logger.info("weights loaded", extra={"fields": {
                    "path": str(path), "model_version": app.state.detector.model_version}})
            except ArtifactError as exc:
                app.state.detector = None
                app.state.load_error = str(exc)
                logger.error("weights not loaded", extra={"fields": {
                    "path": str(path), "error": str(exc)}})
        yield

    app = FastAPI(
        title="ppe-safety-vision",
        version=__version__,
        summary="Detect PPE items and assess per-person compliance (research use only).",
        lifespan=lifespan,
    )
    app.state.detector = detector
    app.state.load_error = None if detector is not None else ""

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        detector_now = getattr(app.state, "detector", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(detector_now, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": duration_ms}})
        return response

    def require_detector() -> PPEDetector:
        det = getattr(app.state, "detector", None)
        if det is None:
            raise HTTPException(
                status_code=503,
                detail=f"weights not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}")
        return det

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__,
                              uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        det = require_detector()
        return ReadyResponse(status="ready", model_version=det.model_version,
                             weights_sha256=str(det.metadata.get("weights_sha256", "")))

    @app.get("/model")
    def describe() -> dict[str, Any]:
        det = require_detector()
        return {
            "model_version": det.model_version,
            "classes": det.names,
            "default_conf": det.default_conf,
            "disclaimer": DISCLAIMER,
            **det.metadata,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        body: PredictRequest,
        x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None,
    ) -> PredictResponse:
        det = require_detector()
        try:
            images = [decode_image(payload) for payload in body.images]
            analyses = [det.analyse(image, body.conf if body.conf is not None else None)
                        for image in images]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        flags = sum(1 for a in analyses for p in a["people"] if p["overall"] == "non_compliant")
        logger.info("scored", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(analyses),
            "people": sum(len(a["people"]) for a in analyses), "non_compliant": flags}})
        return PredictResponse(
            request_id=x_request_id or "-",
            model_version=det.model_version,
            predictions=[ImageAnalysis(**a) for a in analyses],
        )

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
