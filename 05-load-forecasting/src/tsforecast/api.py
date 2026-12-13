"""HTTP service around the 24-hour load forecaster.

    uvicorn tsforecast.api:app --port 8000

A request carries the recent history; the response carries the next 24 hours, an empirical 80%
interval and the seasonal-naive reference over the same window, so a caller can see whether the
model is worth its 2 seconds. ``/health`` never touches the model; ``/ready`` does.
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

from tsforecast import __version__
from tsforecast.serving import ArtifactError, ForecastBundle, InputError

MAX_BATCH = 4
DEFAULT_ARTIFACT = Path(os.environ.get("MODEL_ARTIFACT", "artifacts/model.joblib"))

logger = logging.getLogger("tsforecast.api")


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


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    histories: Annotated[list[list[float]], Field(min_length=1, max_length=MAX_BATCH,
                                                 description="hourly kW, oldest first, last value = now")]
    horizon: Annotated[int | None, Field(ge=1, le=168)] = None


class Interval(BaseModel):
    lo: float
    hi: float


class Forecast(BaseModel):
    model: str
    horizon: int
    forecast_kw: list[float]
    interval_80: list[Interval] | None
    interval_source: str
    seasonal_naive_kw: list[float] | None
    fallback_used: bool
    model_version: str


class ForecastResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: list[Forecast]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    uptime_s: float


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    artifact_sha256: str
    horizon: int
    window_days: int


def create_app(bundle: ForecastBundle | None = None,
               artifact_path: str | Path | None = None) -> FastAPI:
    path = Path(artifact_path) if artifact_path is not None else DEFAULT_ARTIFACT
    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
        if bundle is None:
            try:
                app.state.bundle = ForecastBundle.load(path)
                logger.info("artifact loaded", extra={"fields": {
                    "path": str(path), "model_version": app.state.bundle.model_version,
                    "horizon": app.state.bundle.spec.horizon}})
            except ArtifactError as exc:
                app.state.bundle = None
                app.state.load_error = str(exc)
                logger.error("artifact not loaded", extra={"fields": {
                    "path": str(path), "error": str(exc)}})
        yield

    app = FastAPI(
        title="load-forecasting",
        version=__version__,
        summary="24-hour household load forecast, refit on the supplied history.",
        lifespan=lifespan,
    )
    app.state.bundle = bundle
    app.state.load_error = None if bundle is not None else ""

    @app.middleware("http")
    async def log_request(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        current = getattr(app.state, "bundle", None)
        response.headers["x-request-id"] = request_id
        response.headers["x-model-version"] = str(getattr(current, "model_version", "unloaded"))
        logger.info("request", extra={"fields": {
            "request_id": request_id, "method": request.method, "path": request.url.path,
            "status": response.status_code, "duration_ms": duration_ms}})
        return response

    def require_bundle() -> ForecastBundle:
        current = getattr(app.state, "bundle", None)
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
        current = require_bundle()
        return ReadyResponse(status="ready", model_version=current.model_version,
                             artifact_sha256=str(current.metadata.get("artifact_sha256", "")),
                             horizon=current.spec.horizon, window_days=current.spec.window_days)

    @app.get("/model")
    def describe() -> dict[str, Any]:
        current = require_bundle()
        return {
            "model_version": current.model_version,
            "spec": {
                "name": current.spec.name,
                "window_days": current.spec.window_days,
                "horizon": current.spec.horizon,
                "sarima_order": current.spec.sarima_order,
                "sarima_seasonal": current.spec.sarima_seasonal,
            },
            "metrics": current.metrics,
            "has_intervals": bool(current.intervals),
            **current.metadata,
        }

    @app.post("/predict", response_model=ForecastResponse)
    def predict(
        body: ForecastRequest,
        x_request_id: Annotated[str | None, Header(alias="x-request-id")] = None,
    ) -> ForecastResponse:
        current = require_bundle()
        try:
            results = [current.forecast(history, horizon=body.horizon) for history in body.histories]
        except InputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ArtifactError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        logger.info("forecast", extra={"fields": {
            "request_id": x_request_id or "-", "n": len(results),
            "fallback": [r["fallback_used"] for r in results],
            "peak_kw": [round(max(r["forecast_kw"]), 3) for r in results]}})
        return ForecastResponse(
            request_id=x_request_id or "-",
            model_version=current.model_version,
            predictions=[Forecast(**r) for r in results],
        )

    @app.exception_handler(ArtifactError)
    def artifact_error(_: Request, exc: ArtifactError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


app = create_app()
