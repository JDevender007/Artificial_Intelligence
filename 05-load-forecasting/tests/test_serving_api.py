"""Tests for the forecasting serving path: history validation, intervals and the HTTP contract."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tsforecast.api import MAX_BATCH, create_app
from tsforecast.serving import (
    ArtifactError,
    ForecastBundle,
    InputError,
    ModelSpec,
    _seasonal_naive,
)

SPEC = ModelSpec(name="sarima", window_days=8, horizon=24,
                 sarima_order=[2, 0, 1], sarima_seasonal=[1, 1, 1, 24], season=24)
HISTORY = [1.0 + 0.5 * np.sin(2 * np.pi * i / 24) for i in range(8 * 24)]


def stub_fit(values: np.ndarray, horizon: int, spec: ModelSpec):
    return np.linspace(1.0, 2.0, horizon), False


def make_bundle(intervals: bool = True) -> ForecastBundle:
    return ForecastBundle(
        spec=SPEC,
        metrics={"served_subset": {"sarima": {"mae": 0.1}}},
        intervals={"q10": [-0.2] * 24, "q90": [0.3] * 24} if intervals else {},
        metadata={"git_sha": "abcdef1234", "created_utc": "2026-01-02T03:04:05Z"},
    )


def test_forecast_shape_intervals_and_reference() -> None:
    out = make_bundle().forecast(HISTORY, fit_fn=stub_fit)
    assert out["horizon"] == 24 and len(out["forecast_kw"]) == 24
    assert out["forecast_kw"][0] == 1.0 and out["forecast_kw"][-1] == 2.0
    assert out["interval_80"][0] == {"lo": 0.8, "hi": 1.3}
    assert out["seasonal_naive_kw"] == [round(float(v), 4) for v in HISTORY[-24:]]
    assert out["fallback_used"] is False


def test_forecast_without_intervals_says_so() -> None:
    out = make_bundle(intervals=False).forecast(HISTORY, fit_fn=stub_fit)
    assert out["interval_80"] is None
    assert "unavailable" in out["interval_source"]


def test_fallback_flag_is_reported() -> None:
    def failing(values, horizon, spec):
        return _seasonal_naive(np.asarray(values, float), horizon, spec.season), True

    out = make_bundle().forecast(HISTORY, fit_fn=failing)
    assert out["fallback_used"] is True
    assert out["forecast_kw"] == out["seasonal_naive_kw"]


def test_horizon_must_be_within_the_artifact_horizon() -> None:
    bundle = make_bundle()
    assert len(bundle.forecast(HISTORY, horizon=6, fit_fn=stub_fit)["forecast_kw"]) == 6
    for bad in (0, 25):
        with pytest.raises(InputError, match="horizon"):
            bundle.forecast(HISTORY, horizon=bad, fit_fn=stub_fit)


def test_history_validation_rejects_bad_input() -> None:
    bundle = make_bundle()
    cases = [
        ([], "empty"),
        (HISTORY[:100], "at least"),
        ([float("nan")] * (8 * 24), "NaN"),
        ([-1.0] * (8 * 24), "negative"),
        ([1.0] * (367 * 24), "limit"),
    ]
    for history, message in cases:
        with pytest.raises(InputError, match=message):
            bundle.forecast(history, fit_fn=stub_fit)

    # The zero-pad guard only fires when the model window is longer than the minimum history:
    # 192 h clears the 8-day floor but is shorter than this 10-day window.
    wide = ForecastBundle(spec=ModelSpec(name="sarima", window_days=10, horizon=24,
                                         sarima_order=[2, 0, 1], sarima_seasonal=[1, 1, 1, 24]),
                          metrics={}, intervals={}, metadata={})
    with pytest.raises(InputError, match="zero-pad"):
        wide.forecast(HISTORY, fit_fn=stub_fit)


def test_a_wrongly_shaped_model_output_is_an_artifact_error() -> None:
    def short(values, horizon, spec):
        return np.zeros(horizon - 1), False

    with pytest.raises(ArtifactError, match="non-finite or wrongly shaped"):
        make_bundle().forecast(HISTORY, fit_fn=short)


def test_load_reports_a_missing_file_with_the_fix(tmp_path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        ForecastBundle.load(tmp_path / "nope.joblib")


def test_load_rejects_a_bundle_without_a_spec(tmp_path) -> None:
    path = tmp_path / "bad.joblib"
    joblib.dump({"metrics": {}}, path)
    with pytest.raises(ArtifactError, match="not a serving bundle"):
        ForecastBundle.load(path)


def test_load_rejects_intervals_that_do_not_match_the_horizon(tmp_path) -> None:
    path = tmp_path / "bad.joblib"
    joblib.dump({"spec": SPEC.__dict__, "intervals": {"q10": [0.0] * 3, "q90": [0.0] * 24}}, path)
    with pytest.raises(ArtifactError, match="intervals"):
        ForecastBundle.load(path)


def test_load_round_trips_a_real_bundle(tmp_path) -> None:
    path = tmp_path / "ok.joblib"
    joblib.dump({"spec": SPEC.__dict__, "metrics": {"m": 1}, "intervals": {"q10": [-0.1] * 24,
                 "q90": [0.1] * 24}, "metadata": {"git_sha": "abcdef1234"}}, path)
    loaded = ForecastBundle.load(path)
    assert loaded.spec == SPEC and loaded.metadata["artifact_sha256"]
    assert loaded.model_version.startswith("abcdef1-")


def test_real_sarima_fit_returns_finite_values() -> None:
    """One genuine fit: the fallback must not be what makes this pass."""
    out = make_bundle().forecast(HISTORY)
    assert len(out["forecast_kw"]) == 24
    assert all(np.isfinite(out["forecast_kw"]))
    assert out["fallback_used"] is False


def test_health_is_up_before_the_model_is() -> None:
    with TestClient(create_app(artifact_path="missing.joblib")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"histories": [HISTORY]}).status_code == 503


def test_predict_contract(monkeypatch, tmp_path) -> None:
    path = tmp_path / "bundle.joblib"
    joblib.dump({"spec": SPEC.__dict__, "metrics": {}, "intervals": {"q10": [-0.1] * 24,
                 "q90": [0.1] * 24}, "metadata": {"git_sha": "abcdef1234"}}, path)
    # The API calls the real fit; keep the contract test fast by stubbing the module-level function.
    import tsforecast.serving as serving

    monkeypatch.setattr(serving, "_fit_sarima", stub_fit)
    with TestClient(create_app(artifact_path=path)) as client:
        response = client.post("/predict", json={"histories": [HISTORY], "horizon": 12},
                               headers={"x-request-id": "req-6"})
        assert response.status_code == 200
        body = response.json()
        assert response.headers["x-request-id"] == "req-6"
        assert response.headers["x-model-version"].startswith("abcdef1-")
        forecast = body["predictions"][0]
        assert forecast["horizon"] == 12 and len(forecast["forecast_kw"]) == 12
        assert len(forecast["interval_80"]) == 12


def test_predict_rejects_bad_payloads(monkeypatch) -> None:
    import tsforecast.serving as serving

    monkeypatch.setattr(serving, "_fit_sarima", stub_fit)
    with TestClient(create_app(bundle=make_bundle())) as client:
        assert client.post("/predict", json={"histories": []}).status_code == 422
        assert client.post("/predict", json={"histories": [HISTORY[:10]]}).status_code == 422
        assert client.post("/predict", json={"histories": [HISTORY], "horizon": 0}).status_code == 422
        assert client.post("/predict", json={"histories": [HISTORY], "extra": 1}).status_code == 422
        assert client.post("/predict", json={"histories": [HISTORY] * (MAX_BATCH + 1)}).status_code == 422


def test_model_endpoint_describes_the_spec() -> None:
    with TestClient(create_app(bundle=make_bundle())) as client:
        body = client.get("/model").json()
        assert body["spec"]["horizon"] == 24
        assert body["spec"]["window_days"] == 8
        assert body["has_intervals"] is True
