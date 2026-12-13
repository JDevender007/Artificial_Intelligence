"""HTTP service around the tuned inventory policies.

    uvicorn rlinv.api:app --port 8000           # reads RLINV_ARTIFACT (default artifacts/)

POST /predict   {"states": [{"on_hand": 5, "pipeline": [0, 0], "weekday": 5}, ...]} -> order per state
POST /simulate  {"episodes": [{"seed": 100000}, ...]}                              -> one 91-day episode each
GET  /health    liveness only; never touches the artifact
GET  /ready     503 with the reason until the artifact loads and validates
GET  /model     policies, parameters, environment, and the measured metrics

The RL agents are not served: their weights were never committed and need torch. What is served is the
tuned weekday (s, S) heuristic that tied the best RL agent (PPO) in the committed run, and the two
simpler tuned heuristics beside it. See MODEL_CARD.md.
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
from pydantic import BaseModel, ConfigDict, Field

from rlinv import __version__
from rlinv.service import MAX_STATES, ArtifactError, InputError, InventoryPolicyService

DEFAULT_ARTIFACT = Path(os.environ.get("RLINV_ARTIFACT", "artifacts"))

logger = logging.getLogger("rlinv.api")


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


class StateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: Annotated[str | None, Field(default=None, max_length=40,
                                        description="one of the policies in /model; omit for the default")]
    on_hand: Annotated[int, Field(ge=0, le=100_000, description="units on hand now")]
    pipeline: Annotated[list[int], Field(min_length=1, max_length=16,
                                         description="units arriving in 1..lead_time days, soonest first")]
    weekday: Annotated[int, Field(ge=0, le=6, description="0=Mon .. 6=Sun")]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    states: Annotated[list[StateRequest], Field(min_length=1, max_length=MAX_STATES,
                                                description=f"1..{MAX_STATES} inventory states")]


class ActionResponse(BaseModel):
    index: int
    policy: str
    weekday: int
    on_hand: int
    pipeline: list[int]
    position: int
    action: int
    order_qty: int
    reorder_point: float | None
    order_up_to: float | None
    duration_ms: float


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    policy_version: str
    actions: list[ActionResponse]


class EpisodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: Annotated[str | None, Field(default=None, max_length=40,
                                        description="one of the policies in /model; omit for the default")]
    seed: Annotated[int, Field(ge=0, le=2**31 - 1, description="episode seed; 100000..100049 are the held-out set")]


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episodes: Annotated[list[EpisodeRequest], Field(min_length=1, max_length=MAX_STATES,
                                                    description=f"1..{MAX_STATES} episodes to simulate")]


class EpisodeResponse(BaseModel):
    index: int
    policy: str
    seed: int
    profit: float
    fill_rate: float | None
    orders: int
    lost_sales: int
    units_sold: int
    demand: int
    wasted: int
    ending_on_hand: int
    days: int
    duration_ms: float


class SimulateResponse(BaseModel):
    request_id: str
    model_version: str
    policy_version: str
    episodes: list[EpisodeResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    policy_version: str
    policies: list[str]
    default_policy: str
    horizon: int
    lead_time: int
    order_sizes: list[int]


def create_app(artifact_dir: str | Path | None = None,
               service: InventoryPolicyService | None = None) -> FastAPI:
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if getattr(app.state, "svc", None) is None:
            try:
                app.state.svc = InventoryPolicyService.load(directory)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(directory), "model_version": app.state.svc.model_version,
                    "policies": sorted(app.state.svc.policies),
                    "default_policy": app.state.svc.default_policy}})
            except ArtifactError as exc:
                app.state.svc, app.state.load_error = None, str(exc)
                logger.error("artifact not loaded", extra={"fields": {"path": str(directory), "error": str(exc)}})
        yield

    app = FastAPI(
        title="inventory policy service",
        version=__version__,
        summary="Tuned inventory heuristics (base-stock, (s, S), weekday (s, S)) for the Inventory-v0 "
                "environment: order decisions and full-episode simulation. Deterministic; no weights.",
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

    def require_svc() -> InventoryPolicyService:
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
                             policy_version=svc.policy_version, policies=sorted(svc.policies),
                             default_policy=svc.default_policy, horizon=svc.env_params.horizon,
                             lead_time=svc.env_params.lead_time,
                             order_sizes=[int(q) for q in svc.env_params.order_sizes])

    @app.get("/model")
    def describe() -> dict[str, Any]:
        return require_svc().summary()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest,
                x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> PredictResponse:
        svc = require_svc()
        try:
            actions = svc.act_batch([s.model_dump() for s in body.states])
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("predict", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(actions),
            "orders": [a["order_qty"] for a in actions],
            "policies": sorted({a["policy"] for a in actions})}})
        return PredictResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                               policy_version=svc.policy_version,
                               actions=[ActionResponse(**a) for a in actions])

    @app.post("/simulate", response_model=SimulateResponse)
    def simulate(body: SimulateRequest,
                 x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> SimulateResponse:
        svc = require_svc()
        try:
            episodes = svc.simulate_batch([e.model_dump() for e in body.episodes])
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("simulate", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(episodes),
            "seeds": [e["seed"] for e in episodes],
            "policies": sorted({e["policy"] for e in episodes})}})
        return SimulateResponse(request_id=x_request_id or "-", model_version=svc.model_version,
                                policy_version=svc.policy_version,
                                episodes=[EpisodeResponse(**e) for e in episodes])

    return app


app = create_app()
