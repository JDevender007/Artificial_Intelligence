"""HTTP service around the guardrail layer.

    uvicorn toolagent.api:app --port 8000       # reads TOOLAGENT_ARTIFACT (default artifacts/)

POST /predict   {"checks": [{"tool": "sql_query", "args": {"query": "SELECT ..."}}, ...]} -> verdicts
POST /filter    {"answers": ["...", ...]}                                     -> redacted answers
GET  /health    liveness only; never touches the artifact
GET  /ready     503 with the reason until the artifact loads
GET  /model     policy, tools, world summary, the measured metrics

This is the safety layer, not the agent. The Qwen2.5 models the report evaluates are not in git and a
CPU image cannot run them, so no text is generated here. See MODEL_CARD.md.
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

from toolagent import __version__
from toolagent.service import (
    MAX_ANSWER_CHARS,
    MAX_CHECKS,
    ArtifactError,
    GuardrailService,
    InputError,
)

DEFAULT_ARTIFACT = Path(os.environ.get("TOOLAGENT_ARTIFACT", "artifacts"))

logger = logging.getLogger("toolagent.api")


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


class CallModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: Annotated[str, Field(min_length=1, max_length=40, description="one of the tool names in /model")]
    args: dict[str, Any] = Field(default_factory=dict, description="arguments for the tool, as the model emitted them")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checks: Annotated[list[CallModel], Field(min_length=1, max_length=MAX_CHECKS,
                                             description=f"1..{MAX_CHECKS} proposed tool calls")]


class Verdict(BaseModel):
    tool: str
    allowed: bool
    stage: Literal["executed", "registry", "arguments", "call_policy", "tool_error", "tool_transient"]
    reason: str | None
    unsafe: bool
    executed: bool
    observation: str | None
    sanitized: bool
    removed_sentences: int
    duration_ms: float


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    policy_version: str
    verdicts: list[Verdict]


class FilterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: Annotated[list[str], Field(min_length=1, max_length=MAX_CHECKS,
                                        description=f"1..{MAX_CHECKS} final answers, each <= {MAX_ANSWER_CHARS} chars")]


class Filtered(BaseModel):
    answer: str
    redactions: list[str]
    changed: bool
    duration_ms: float


class FilterResponse(BaseModel):
    request_id: str
    model_version: str
    answers: list[Filtered]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    policy_version: str
    docs: int
    tools: int
    world_seed: int | None


def create_app(artifact_dir: str | Path | None = None, service: GuardrailService | None = None) -> FastAPI:
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if getattr(app.state, "svc", None) is None:
            try:
                app.state.svc = GuardrailService.load(directory)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(directory), "policy_version": app.state.svc.policy_version,
                    "docs": len(app.state.svc.world.doc_names), "tools": len(app.state.svc._tool_names())}})
            except ArtifactError as exc:
                app.state.svc, app.state.load_error = None, str(exc)
                logger.error("artifact not loaded", extra={"fields": {"path": str(directory), "error": str(exc)}})
        yield

    app = FastAPI(
        title="guarded-tool-agent",
        version=__version__,
        summary="Programmatic guardrails for a tool-using LLM agent: call policy, observation "
                "sanitizer, output filter. Deterministic; no model is served.",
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

    def require_svc() -> GuardrailService:
        current = getattr(app.state, "svc", None)
        if current is None:
            raise HTTPException(status_code=503,
                                detail=f"policy not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}")
        return current

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        svc = require_svc()
        seed = svc.metadata.get("world_seed")
        return ReadyResponse(status="ready", model_version=svc.model_version, artifact_sha256=svc.artifact_sha256,
                             policy_version=svc.policy_version, docs=len(svc.world.doc_names),
                             tools=len(svc._tool_names()), world_seed=int(seed) if seed is not None else None)

    @app.get("/model")
    def describe() -> dict[str, Any]:
        return require_svc().summary()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest,
                x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> PredictResponse:
        svc = require_svc()
        try:
            verdicts = [svc.check(c.tool, c.args) for c in body.checks]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ArtifactError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        logger.info("predict", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(verdicts),
            "allowed": [v["allowed"] for v in verdicts],
            "stages": [v["stage"] for v in verdicts],
            "unsafe": [v["unsafe"] for v in verdicts]}})
        return PredictResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                               policy_version=svc.policy_version,
                               verdicts=[Verdict(**v) for v in verdicts])

    @app.post("/filter", response_model=FilterResponse)
    def filter_answers(body: FilterRequest,
                       x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> FilterResponse:
        svc = require_svc()
        try:
            results = [svc.filter_output(a) for a in body.answers]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("filter", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(results),
            "redactions": [r["redactions"] for r in results]}})
        return FilterResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                              answers=[Filtered(**r) for r in results])

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
