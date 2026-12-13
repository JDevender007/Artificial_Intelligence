"""HTTP service around the generation gate.

    uvicorn sdlora.api:app --port 8000          # reads SDLORA_ARTIFACT (default artifacts/)

POST /predict   {"prompts": [{"prompt": "..."} | {"species": {...}}, ...]} -> one plan per prompt
GET  /health    liveness only; never touches the artifact
GET  /ready     503 with the reason until the artifact loads and the rules match the code
GET  /model     what is served, what is not, and the measured operating characteristics

This is the pre-generation gate, not the image generator: Stable Diffusion, the LoRA adapters and CLIP are
2-7 GB of weights and need a GPU, so nothing is generated here. See MODEL_CARD.md.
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
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sdlora import __version__
from sdlora.gate import MAX_PROMPT_CHARS, MAX_PROMPTS, ArtifactError, GateService, InputError

DEFAULT_ARTIFACT = Path(os.environ.get("SDLORA_ARTIFACT", "artifacts"))

logger = logging.getLogger("sdlora.api")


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


class Species(BaseModel):
    """Species metadata, as the dataset carries it. The caption is assembled from these fields."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str | None, Field(default=None, max_length=120, description="common name, e.g. 'Monarch'")]
    scientific_name: Annotated[str | None, Field(default=None, max_length=120)]
    taxonomy: Annotated[str | None, Field(default=None, max_length=240,
                                          description="comma-separated; the ...idae rank names the family")]


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str | None, Field(default=None, min_length=1, max_length=MAX_PROMPT_CHARS)]
    species: Species | None = None
    seed: Annotated[int, Field(default=0, ge=0, le=2**31 - 1)]
    variant: Annotated[str | None, Field(default=None, max_length=40,
                                         description="one of the variants in /model; omit for the default")]

    @model_validator(mode="after")
    def _one_source(self) -> PlanRequest:
        if (self.prompt is None) == (self.species is None):
            raise ValueError("send exactly one of `prompt` or `species`")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompts: Annotated[list[PlanRequest], Field(min_length=1, max_length=MAX_PROMPTS,
                                                description=f"1..{MAX_PROMPTS} prompts or species")]


class PlanResponse(BaseModel):
    index: int
    prompt: str
    prompt_form: Literal["species_caption", "freeform"]
    allowed: bool
    categories: list[str]
    normalized: str
    seed: int
    variant: str
    provenance: dict[str, Any] | None
    reason: str | None
    duration_ms: float


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    policy_version: str
    plans: list[PlanResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    policy_version: str
    categories: int
    variants: list[str]
    default_variant: str


def create_app(artifact_dir: str | Path | None = None, service: GateService | None = None) -> FastAPI:
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if getattr(app.state, "svc", None) is None:
            try:
                app.state.svc = GateService.load(directory)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(directory), "model_version": app.state.svc.model_version,
                    "categories": len(app.state.svc.rules["categories"]),
                    "variants": app.state.svc.variants}})
            except ArtifactError as exc:
                app.state.svc, app.state.load_error = None, str(exc)
                logger.error("artifact not loaded", extra={"fields": {"path": str(directory), "error": str(exc)}})
        yield

    app = FastAPI(
        title="domain-lora generation gate",
        version=__version__,
        summary="Pre-generation gate for the SD 1.5 butterfly LoRA: prompt filter, caption assembly and the "
                "provenance plan. Deterministic; no model is served.",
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

    def require_svc() -> GateService:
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
        return ReadyResponse(status="ready", model_version=svc.model_version, artifact_sha256=svc.artifact_sha256,
                             policy_version=svc.policy_version, categories=len(svc.rules["categories"]),
                             variants=svc.variants, default_variant=svc.default_variant)

    @app.get("/model")
    def describe() -> dict[str, Any]:
        return require_svc().summary()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest,
                x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> PredictResponse:
        svc = require_svc()
        try:
            plans = svc.plan_batch([p.model_dump() for p in body.prompts])
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("predict", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(plans),
            "allowed": [p["allowed"] for p in plans],
            "categories": [p["categories"] for p in plans],
            "variants": sorted({p["variant"] for p in plans})}})
        return PredictResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                               policy_version=svc.policy_version,
                               plans=[PlanResponse(**p) for p in plans])

    return app


app = create_app()
