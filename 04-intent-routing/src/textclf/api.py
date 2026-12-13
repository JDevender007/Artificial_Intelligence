"""HTTP service around the intent router.

    uvicorn textclf.api:app --port 8000

The response answers the question a routing service actually has to answer: which intent, how
confident, and whether that confidence is high enough to skip a human. ``/health`` never touches
the model; ``/ready`` does.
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

from textclf import __version__
from textclf.serving import MAX_TEXT_CHARS, MAX_TEXTS, ArtifactError, InputError, IntentRouter

DEFAULT_ARTIFACT = Path(os.environ.get("MODEL_ARTIFACT", "artifacts/model.joblib"))

logger = logging.getLogger("textclf.api")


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

    texts: Annotated[list[str], Field(min_length=1, max_length=MAX_TEXTS,
                                      description="customer messages, one intent each")]
    top_k: Annotated[int, Field(ge=1, le=10)] = 3
    threshold: Annotated[float, Field(gt=0.0, lt=1.0)] | None = None


class Alternative(BaseModel):
    intent: str
    probability: float


class RoutedMessage(BaseModel):
    intent: str
    confidence: float
    alternatives: list[Alternative]
    route: Literal["auto", "human"]


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float
    predictions: list[RoutedMessage]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    warnings: list[str]


def create_app(router: IntentRouter | None = None,
               artifact_path: str | Path | None = None) -> FastAPI:
    """Build the app. Tests pass ``router`` to skip the filesystem."""
    path = Path(artifact_path) if artifact_path is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if router is None:
            try:
                app.state.router = IntentRouter.load(path)
                for warning in app.state.router.warnings():
                    logger.warning("artifact warning", extra={"fields": {"warning": warning}})
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(path), "model_version": app.state.router.model_version,
                    "threshold": app.state.router.threshold}})
            except ArtifactError as exc:
                app.state.router = None
                app.state.load_error = str(exc)
                logger.error("artifact not loaded", extra={"fields": {
                    "path": str(path), "error": str(exc)}})
        yield

    app = FastAPI(
        title="intent-routing",
        version=__version__,
        summary="Banking77 intent classification with a confidence-gated human hand-off.",
        lifespan=lifespan,
    )
    app.state.router = router
    app.state.load_error = None if router is not None else ""

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        model = getattr(app.state, "router", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(model, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": duration_ms}})
        return response

    def require_router() -> IntentRouter:
        current = getattr(app.state, "router", None)
        if current is None:
            raise HTTPException(
                status_code=503,
                detail=f"model not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}",
            )
        return current

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__,
                              uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        current = require_router()
        return ReadyResponse(status="ready", model_version=current.model_version,
                             artifact_sha256=str(current.metadata.get("artifact_sha256", "")),
                             warnings=current.warnings())

    @app.get("/model")
    def describe() -> dict[str, Any]:
        current = require_router()
        return {
            "model_version": current.model_version,
            "n_labels": len(current.labels),
            "threshold": current.threshold,
            "labels": current.labels,
            "input": {"max_texts": MAX_TEXTS, "max_chars": MAX_TEXT_CHARS},
            **current.metadata,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        body: PredictRequest,
        x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None,
    ) -> PredictResponse:
        current = require_router()
        try:
            results = current.route(body.texts, top_k=body.top_k, threshold=body.threshold)
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        cut = current.threshold if body.threshold is None else body.threshold
        logger.info("routed", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(results),
            "auto": sum(1 for r in results if r.route == "auto"),
            "human": sum(1 for r in results if r.route == "human"),
            "intents": [r.intent for r in results]}})
        return PredictResponse(
            request_id=x_request_id or "-",
            model_version=current.model_version,
            threshold=cut,
            predictions=[RoutedMessage(**r.to_dict()) for r in results],
        )

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
