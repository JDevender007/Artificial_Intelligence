"""HTTP service around the credit-default model.

Two endpoints matter operationally and are separated on purpose:

* ``/health`` -- liveness. Answers 200 without touching the model, so a container that
  cannot load its artifact is *not* restarted in a loop.
* ``/ready`` -- readiness. Answers 503 until the artifact is loaded, so a load balancer
  stops sending traffic but the orchestrator leaves the process alone.

Run locally::

    uvicorn credit_default.api:app --host 0.0.0.0 --port 8000

Every request logs one JSON line with a request id, status, duration and the decision
counts, which is what the runbook's dashboards parse.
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

from credit_default import __version__
from credit_default.serving import (
    Artifact,
    ArtifactError,
    InputError,
    load_artifact,
    score,
    version_warnings,
)

MAX_BATCH = 256
DEFAULT_ARTIFACT = Path(os.environ.get("MODEL_ARTIFACT", "artifacts/model.joblib"))

logger = logging.getLogger("credit_default.api")


class JsonFormatter(logging.Formatter):
    """One JSON object per line: the format every log shipper expects."""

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
    """Install the JSON formatter once, without duplicating handlers on re-import."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


class CreditApplication(BaseModel):
    """One credit application, with the ranges the training data supports.

    ``extra="forbid"`` is a fairness control: SEX / EDUCATION / MARRIAGE / AGE are not
    accepted at all, so a caller cannot send them and cannot build a habit of relying on
    them. The training pipeline drops them too; this just makes it impossible to try.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    LIMIT_BAL: int = Field(ge=1, description="credit limit, NT dollars")
    PAY_1: int = Field(ge=-2, le=9)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: int
    BILL_AMT2: int
    BILL_AMT3: int
    BILL_AMT4: int
    BILL_AMT5: int
    BILL_AMT6: int
    PAY_AMT1: int = Field(ge=0)
    PAY_AMT2: int = Field(ge=0)
    PAY_AMT3: int = Field(ge=0)
    PAY_AMT4: int = Field(ge=0)
    PAY_AMT5: int = Field(ge=0)
    PAY_AMT6: int = Field(ge=0)


class PredictRequest(BaseModel):
    """A batch of applications. One row per request is fine but wasteful."""

    model_config = ConfigDict(extra="forbid")
    records: Annotated[list[CreditApplication], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    default_probability: float
    decision: Literal["approve", "review"]
    threshold: float
    model_version: str


class PredictResponse(BaseModel):
    request_id: str
    model: str
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str


def create_app(artifact: Artifact | None = None, artifact_path: str | Path | None = None) -> FastAPI:
    """Build the app. Pass ``artifact`` in tests to skip the filesystem entirely."""
    path = Path(artifact_path) if artifact_path is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if artifact is None:
            try:
                app.state.artifact = load_artifact(path)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(path), "model_version": app.state.artifact.model_version}})
                for warning in version_warnings(app.state.artifact):
                    logger.warning("version mismatch", extra={"fields": {"warning": warning}})
            except ArtifactError as exc:
                app.state.artifact = None
                app.state.load_error = str(exc)
                logger.error("artifact not loaded", extra={"fields": {
                    "path": str(path), "error": str(exc)}})
        yield

    app = FastAPI(
        title="credit-default",
        version=__version__,
        summary="Probability of credit-card default next month, with a review threshold.",
        lifespan=lifespan,
    )
    app.state.artifact = artifact
    app.state.load_error = None if artifact is not None else ""
    app.state.started = started

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response: Response
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("unhandled error", extra={"fields": {
                "request_id": request_id, "path": request.url.path,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2)}})
            raise
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(
            getattr(getattr(app.state, "artifact", None), "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
        }})
        return response

    def require_artifact() -> Artifact:
        art = getattr(app.state, "artifact", None)
        if art is None:
            raise HTTPException(
                status_code=503,
                detail=f"model not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}",
            )
        return art

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness only: intentionally does not check the model."""
        return HealthResponse(status="ok", version=__version__,
                              uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        art = require_artifact()
        return ReadyResponse(status="ready", model_version=art.model_version,
                             artifact_sha256=str(art.metadata.get("artifact_sha256", "")))

    @app.get("/model")
    def model_card() -> dict[str, Any]:
        """Artifact provenance and the metrics measured when it was exported."""
        art = require_artifact()
        return {"model_version": art.model_version, **art.metadata}

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        body: PredictRequest,
        x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None,
    ) -> PredictResponse:
        art = require_artifact()
        records = [row.model_dump() for row in body.records]
        try:
            predictions = score(art, records)
        except InputError as exc:  # pydantic already checked shape; this is the backstop
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        reviews = sum(1 for p in predictions if p["decision"] == "review")
        logger.info("scored", extra={"fields": {
            "request_id": x_request_id or "-",
            "n": len(predictions),
            "reviews": reviews,
            "approves": len(predictions) - reviews,
        }})
        return PredictResponse(
            request_id=x_request_id or "-",
            model=str(art.metadata.get("model", "unknown")),
            predictions=[Prediction(**p) for p in predictions],
        )

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
