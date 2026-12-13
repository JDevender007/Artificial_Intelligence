"""HTTP service around the exported two-tower recommender.

    uvicorn movierec.service:app --port 8000          # reads MOVIEREC_SERVE_DIR (default artifacts/serve)

GET  /health                     liveness only: never touches the artifact
GET  /ready                      503 with the reason until the artifact loads
GET  /model                      what is loaded: model, prior, metrics, checkpoint SHA-256
GET  /recommend/{user_id}?k=10   known MovieLens user: precomputed embedding (history up to test)
POST /recommend/cold             new user: gender/age/occupation + liked movie ids -> user tower on the fly

The ranking itself lives in ``movierec.serving`` so it can be tested without HTTP. Scores are inner
products, not probabilities: there is no confidence threshold to apply, and the model card says why.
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

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .data import AGES, N_OCC
from .serving import ArtifactError, InputError, Recommender

DEFAULT_SERVE_DIR = Path(os.environ.get("MOVIEREC_SERVE_DIR", "artifacts/serve"))

logger = logging.getLogger("movierec.service")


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


class ColdUser(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["F", "M"]
    age: int = Field(description=f"MovieLens age code, one of {AGES}")
    occupation: int = Field(ge=0, lt=N_OCC, description=f"MovieLens occupation code, 0..{N_OCC - 1}")
    liked_movie_ids: list[int] = Field(default_factory=list, max_length=200,
                                       description="raw MovieLens movie ids; unknown ids are ignored")
    k: int = Field(default=10, ge=1, le=100)


class Item(BaseModel):
    movie_id: int
    title: str
    genres: str
    score: float


class Recommendation(BaseModel):
    user: str
    index: str
    model_version: str
    items: list[Item]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    checkpoint_sha256: str
    items: int
    users: int
    index: str


def create_app(serve_dir: str | Path | None = None, recommender: Recommender | None = None) -> FastAPI:
    directory = Path(serve_dir) if serve_dir is not None else DEFAULT_SERVE_DIR
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if getattr(app.state, "rec", None) is None:
            try:
                app.state.rec = Recommender(directory)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(directory), "items": len(app.state.rec.item_raw),
                    "users": len(app.state.rec.user_of), "prior_alpha": app.state.rec.prior_alpha}})
            except ArtifactError as exc:
                app.state.rec, app.state.load_error = None, str(exc)
                logger.error("artifact not loaded", extra={"fields": {"path": str(directory), "error": str(exc)}})
        yield

    app = FastAPI(
        title="movierec",
        version=__version__,
        summary="MovieLens-1M top-k retrieval with a two-tower model, hit through an exact or FAISS index.",
        lifespan=lifespan,
    )
    app.state.rec = recommender
    app.state.load_error = "" if recommender is not None else None

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        current = getattr(app.state, "rec", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(current, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": round((time.perf_counter() - t0) * 1000, 2)}})
        return response

    def require_rec() -> Recommender:
        current = getattr(app.state, "rec", None)
        if current is None:
            raise HTTPException(status_code=503,
                                detail=f"model not loaded: {getattr(app.state, 'load_error', '') or 'unknown reason'}")
        return current

    def to_items(rec: Recommender, hits: list[tuple[int, float]]) -> list[Item]:
        return [Item(movie_id=int(rec.item_raw[i]), title=rec.titles[i], genres=rec.genres[i], score=round(s, 6))
                for i, s in hits]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, uptime_s=round(time.monotonic() - started, 3))

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        rec = require_rec()
        return ReadyResponse(status="ready", model_version=rec.model_version,
                             checkpoint_sha256=rec.checkpoint_sha256, items=len(rec.item_raw),
                             users=len(rec.user_of), index=rec.index.kind)

    @app.get("/model")
    def describe() -> dict[str, Any]:
        rec = require_rec()
        return {
            "model_version": rec.model_version,
            "checkpoint_sha256": rec.checkpoint_sha256,
            "items": len(rec.item_raw),
            "users": len(rec.user_of),
            "index": rec.index.kind,
            "dim": int(rec.index.vecs.shape[1]),
            "history_len": rec.history_len,
            "prior_alpha": rec.prior_alpha,
            "metrics": rec.metrics,
            **rec.metadata,
        }

    @app.get("/recommend/{user_id}", response_model=Recommendation)
    def recommend(user_id: int, k: int = Query(10, ge=1, le=100),
                  x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> Recommendation:
        rec = require_rec()
        try:
            hits = rec.recommend_indices(user_id, k)
        except KeyError:
            raise HTTPException(404, f"unknown user {user_id}; use POST /recommend/cold") from None
        except InputError as exc:
            raise HTTPException(422, str(exc)) from None
        logger.info("recommend", extra={"fields": {
            "request_id": x_request_id or "-", "user": user_id, "k": k,
            "top": int(rec.item_raw[hits[0][0]]) if hits else None}})
        return Recommendation(user=str(user_id), index=rec.index.kind, model_version=rec.model_version,
                              items=to_items(rec, hits))

    @app.post("/recommend/cold", response_model=Recommendation)
    def recommend_cold(body: ColdUser,
                       x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None) -> Recommendation:
        rec = require_rec()
        try:
            hits = rec.recommend_cold(body.gender, body.age, body.occupation, body.liked_movie_ids, body.k)
        except InputError as exc:
            raise HTTPException(422, str(exc)) from None
        logger.info("recommend_cold", extra={"fields": {
            "request_id": x_request_id or "-", "k": body.k, "liked": len(body.liked_movie_ids),
            "top": int(rec.item_raw[hits[0][0]]) if hits else None}})
        return Recommendation(user="cold", index=rec.index.kind, model_version=rec.model_version,
                              items=to_items(rec, hits))

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


def __getattr__(name: str) -> Any:  # `uvicorn movierec.service:app` builds the app on first access
    if name == "app":
        return create_app()
    raise AttributeError(name)
