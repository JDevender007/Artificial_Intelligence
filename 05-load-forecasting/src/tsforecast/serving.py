"""Serving path: 24-hour-ahead load forecast from a history window.

The served model is SARIMA — the strongest classical model in the committed backtest
(MAE 0.4462 kW, MASE 0.6523 over 329 origins) and the only one whose parameters can be re-estimated
from the request itself, with no checkpoint to ship. It is refitted on the last ``window_days`` of
the supplied history, exactly as the backtest refits it, which costs ~2 s per call: this is a
batch endpoint, not a real-time one.

The 80% interval is not a model assumption. It is the empirical 10th/90th percentile of
``y - yhat`` per horizon step, measured on the same origins the artifact was scored on and stored
in the bundle. If the artifact has no intervals, the response says so instead of inventing one.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

MAX_HISTORY_DAYS = 366
MIN_HISTORY_DAYS = 8  # fewer than the 28-day window cannot be scored on the same footing


class ArtifactError(RuntimeError):
    """The artifact is missing, unreadable, or lacks a usable model spec."""


class InputError(ValueError):
    """The history is too short, too long, empty or contains non-finite/negative values."""


FitFn = Callable[[np.ndarray, int, "ModelSpec"], tuple[np.ndarray, bool]]


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to refit the served forecaster from raw history."""

    name: str
    window_days: int
    horizon: int
    sarima_order: list[int]
    sarima_seasonal: list[int]
    season: int = 24


@dataclass(frozen=True)
class ForecastBundle:
    """A model spec, its measured metrics and the per-step residual quantiles."""

    spec: ModelSpec
    metrics: dict[str, Any]
    intervals: dict[str, list[float]]  # {"q10": [...horizon], "q90": [...]}
    metadata: dict[str, Any]

    @property
    def model_version(self) -> str:
        sha = str(self.metadata.get("git_sha", "unknown"))[:7]
        stamp = str(self.metadata.get("created_utc", "unknown")).replace(":", "").replace("-", "")
        return f"{sha}-{stamp}"

    @classmethod
    def load(cls, path: str | Path) -> ForecastBundle:
        """Read a joblib bundle written by ``scripts/export_model.py``.

        Raises:
            ArtifactError: missing file, missing spec keys, or a horizon/interval mismatch.
        """
        path = Path(path)
        if not path.is_file():
            raise ArtifactError(
                f"no artifact at {path}; run `python scripts/export_model.py --config configs/serve.yaml`"
            )
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - one typed error for the API
            raise ArtifactError(f"cannot read {path}: {exc}") from exc
        if not isinstance(bundle, dict) or "spec" not in bundle:
            raise ArtifactError(f"{path} is not a serving bundle (expected a spec)")

        raw = dict(bundle["spec"])
        try:
            spec = ModelSpec(
                name=str(raw["name"]),
                window_days=int(raw["window_days"]),
                horizon=int(raw["horizon"]),
                sarima_order=[int(x) for x in raw["sarima_order"]],
                sarima_seasonal=[int(x) for x in raw["sarima_seasonal"]],
                season=int(raw.get("season", 24)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactError(f"{path} has an incomplete spec: {exc}") from exc
        if spec.window_days < MIN_HISTORY_DAYS or not 1 <= spec.horizon <= 168:
            raise ArtifactError(f"{path}: window_days={spec.window_days}, horizon={spec.horizon} is out of range")

        intervals = dict(bundle.get("intervals") or {})
        if intervals and any(len(intervals.get(k, [])) != spec.horizon for k in ("q10", "q90")):
            raise ArtifactError(f"{path}: intervals do not match horizon {spec.horizon}")

        metadata = dict(bundle.get("metadata") or {})
        metadata.setdefault("artifact_sha256", sha256_file(path))
        return cls(spec=spec, metrics=dict(bundle.get("metrics") or {}), intervals=intervals,
                   metadata=metadata)

    def forecast(self, history: list[float] | list[int], horizon: int | None = None,
                 fit_fn: FitFn | None = None, with_reference: bool = True) -> dict[str, Any]:
        """Forecast the next hours from a history whose last value is the most recent hour.

        Args:
            history: hourly kW values, oldest first. Must cover ``window_days`` and be at least
                ``MIN_HISTORY_DAYS``; the model only reads the last ``window_days``.
            horizon: hours to forecast, default and maximum are the artifact's horizon.
            fit_fn: override for tests; defaults to the SARIMA fit.
            with_reference: also return the seasonal-naive forecast over the same history.

        Raises:
            InputError: bad history, or a horizon outside ``1..spec.horizon``.
        """
        values = _validate_history(history, self.spec.window_days)
        h = self.spec.horizon if horizon is None else int(horizon)
        if not 1 <= h <= self.spec.horizon:
            raise InputError(f"horizon must be in 1..{self.spec.horizon}; got {h}")

        fit = fit_fn or _fit_sarima
        yhat, fell_back = fit(values, h, self.spec)
        yhat = np.asarray(yhat, dtype=float)
        if yhat.shape != (h,) or not np.isfinite(yhat).all():
            raise ArtifactError("the model returned a non-finite or wrongly shaped forecast")

        out: dict[str, Any] = {
            "model": self.spec.name,
            "horizon": h,
            "forecast_kw": [round(float(v), 4) for v in yhat],
            "fallback_used": bool(fell_back),
            "model_version": self.model_version,
        }
        if self.intervals:
            lo, hi = self.intervals["q10"], self.intervals["q90"]
            out["interval_80"] = [{"lo": round(float(yhat[i] + lo[i]), 4),
                                   "hi": round(float(yhat[i] + hi[i]), 4)} for i in range(h)]
            out["interval_source"] = "empirical residual quantiles from the scoring origins"
        else:
            out["interval_80"] = None
            out["interval_source"] = "unavailable: this artifact carries no residual quantiles"

        if with_reference:
            out["seasonal_naive_kw"] = [round(float(v), 4)
                                        for v in _seasonal_naive(values, h, self.spec.season)]
        return out


def _validate_history(history: list[float] | list[int], window_days: int) -> np.ndarray:
    if not history:
        raise InputError("history is empty")
    arr = np.asarray(history, dtype=float)
    if arr.ndim != 1:
        raise InputError("history must be a flat list of hourly values")
    if not np.isfinite(arr).all():
        raise InputError("history contains NaN or infinite values")
    if (arr < 0).any():
        raise InputError("history contains negative load; this target is non-negative kW")
    hours = len(arr)
    if hours > MAX_HISTORY_DAYS * 24:
        raise InputError(f"history is {hours} hours; the limit is {MAX_HISTORY_DAYS * 24}")
    if hours < MIN_HISTORY_DAYS * 24:
        raise InputError(f"history is {hours} hours; at least {MIN_HISTORY_DAYS * 24} are required")
    if hours < window_days * 24:
        raise InputError(
            f"history is {hours} hours; the model needs the last {window_days * 24} "
            f"({window_days} days) and would silently zero-pad a shorter window"
        )
    return arr


def _seasonal_naive(values: np.ndarray, horizon: int, season: int) -> np.ndarray:
    last = values[-season:]
    return np.resize(last, horizon)


def _fit_sarima(values: np.ndarray, horizon: int, spec: ModelSpec) -> tuple[np.ndarray, bool]:
    """Refit SARIMA on the last ``window_days``; fall back to seasonal naive on failure.

    The fallback is the same one the backtest uses, so a served forecast can never be a NaN.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    window = values[-spec.window_days * 24:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = SARIMAX(window, order=tuple(spec.sarima_order),
                            seasonal_order=tuple(spec.sarima_seasonal))
            result = model.fit(disp=False, maxiter=50)
            out = np.asarray(result.forecast(horizon), dtype=float)
        except (ValueError, np.linalg.LinAlgError):
            out = np.full(horizon, np.nan)
    if not np.isfinite(out).all():
        return _seasonal_naive(window, horizon, spec.season), True
    return out, False


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
