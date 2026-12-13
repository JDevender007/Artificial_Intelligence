"""HTTP service around the retrieval + evidence pipeline.

    uvicorn ragqa.api:app --port 8000          # reads RAGQA_ARTIFACT (default artifacts/)

POST /predict   {"questions": ["...", ...], "k": 5} -> quoted answer or an explained abstention
GET  /health    liveness only; never touches the artifact
GET  /ready     503 with the reason until the artifact loads
GET  /model     chunker, threshold, measured metrics, dataset summary, versions

The answer is a span quoted from a cited passage; this service does not generate text. That is a
deliberate limit, not an omission: the report's fine-tuned generator needs Qwen2.5-1.5B and a LoRA
adapter that are not in git. See MODEL_CARD.md.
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

from ragqa import __version__
from ragqa.serving import MAX_K, MAX_QUESTION_CHARS, ArtifactError, InputError, RagService

MAX_BATCH = 8
DEFAULT_ARTIFACT = Path(os.environ.get("RAGQA_ARTIFACT", "artifacts"))

logger = logging.getLogger("ragqa.api")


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

    questions: Annotated[list[str], Field(min_length=1, max_length=MAX_BATCH,
                                          description=f"1..{MAX_BATCH} questions, each <= {MAX_QUESTION_CHARS} chars")]
    k: Annotated[int, Field(ge=1, le=MAX_K, description="passages to return per question")] = 5


class Citation(BaseModel):
    rank: int
    article: str
    cid: int


class Passage(BaseModel):
    rank: int
    cid: int
    article: str
    text: str
    start: int
    end: int
    score: float


class Prediction(BaseModel):
    question: str
    answer: str | None
    abstained: bool
    reason: str
    citations: list[Citation]
    passages: list[Passage]
    standout: float
    threshold: float
    reader: str


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    chunks: int
    chunker: str
    k_context: int


def create_app(artifact_dir: str | Path | None = None, service: RagService | None = None) -> FastAPI:
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if getattr(app.state, "svc", None) is None:
            try:
                app.state.svc = RagService(directory)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(directory), "chunks": len(app.state.svc.chunks),
                    "chunker": app.state.svc.chunker, "threshold": app.state.svc.threshold}})
            except ArtifactError as exc:
                app.state.svc, app.state.load_error = None, str(exc)
                logger.error("artifact not loaded", extra={"fields": {"path": str(directory), "error": str(exc)}})
        yield

    app = FastAPI(
        title="openbook-qa",
        version=__version__,
        summary="SQuAD retrieval with a calibrated abstention gate; answers are quoted spans, not generated text.",
        lifespan=lifespan,
    )
    app.state.svc = service
    app.state.load_error = "" if service is not None else None

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        current = getattr(app.state, "svc", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(current, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": round((time.perf_counter() - t0) * 1000, 2)}})
        return response

    def require_svc() -> RagService:
        current = getattr(app.state, "svc", None)
        if current is None:
            raise HTTPException(status_code=503,
                                detail=f"model not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}")
        return current

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        svc = require_svc()
        return ReadyResponse(status="ready", model_version=svc.model_version, artifact_sha256=svc.artifact_sha256,
                             chunks=len(svc.chunks), chunker=svc.chunker, k_context=svc.k_context)

    @app.get("/model")
    def describe() -> dict[str, Any]:
        svc = require_svc()
        return {
            "model_version": svc.model_version,
            "artifact_sha256": svc.artifact_sha256,
            "chunker": svc.chunker,
            "method": svc.method,
            "k_context": svc.k_context,
            "chunks": len(svc.chunks),
            "standout_threshold": svc.threshold,
            "reader": "extractive quote (RuleGenerator); the fine-tuned generator is not served",
            "metrics": svc.metrics,
            **svc.metadata,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest,
                x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> PredictResponse:
        svc = require_svc()
        try:
            results = [svc.answer(q, body.k) for q in body.questions]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ArtifactError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        logger.info("predict", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(results),
            "abstained": [r["abstained"] for r in results],
            "standout": [r["standout"] for r in results]}})
        return PredictResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                               predictions=[Prediction(**{k: v for k, v in r.items() if k != "model_version"})
                                            for r in results])

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
