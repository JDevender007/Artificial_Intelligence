"""Tests for the serving path: artifact loading, input validation and the HTTP contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic
from fastapi.testclient import TestClient

from credit_default.api import MAX_BATCH, create_app
from credit_default.models import build_pipeline
from credit_default.serving import (
    REQUIRED_INPUTS,
    Artifact,
    InputError,
    load_artifact,
    records_to_frame,
    score,
)


@pytest.fixture(scope="module")
def artifact() -> Artifact:
    """A real (tiny) fitted pipeline, so the tests exercise sklearn, not a mock."""
    df = make_synthetic(600, seed=3)
    x = df.drop(columns=["ID", "default"])
    y = df["default"]
    pipe = build_pipeline("logreg", seed=0, pos_weight=None)
    pipe.fit(x, y)
    prob = np.asarray(pipe.predict_proba(x))[:, 1]
    return Artifact(
        pipeline=pipe,
        threshold=float(np.quantile(prob, 0.8)),
        metadata={"model": "logreg", "git_sha": "abcdef1234", "created_utc": "2026-01-02T03:04:05Z"},
    )


def payload(artifact_row: dict[str, int]) -> dict[str, int]:
    return {k: artifact_row[k] for k in REQUIRED_INPUTS}


def one_row(**overrides: int) -> dict[str, int]:
    row = payload(make_synthetic(1, seed=7).iloc[0].to_dict())
    row.update(overrides)
    return row


def test_unknown_field_is_rejected_rather_than_ignored() -> None:
    row = one_row()
    row["SEX"] = 2
    with pytest.raises(InputError, match="unknown field"):
        records_to_frame([row])


def test_missing_field_names_the_field() -> None:
    row = one_row()
    del row["PAY_3"]
    with pytest.raises(InputError, match="PAY_3"):
        records_to_frame([row])


def test_impossible_values_are_rejected() -> None:
    with pytest.raises(InputError, match="LIMIT_BAL"):
        records_to_frame([one_row(LIMIT_BAL=0)])
    with pytest.raises(InputError, match="PAY_1"):
        records_to_frame([one_row(PAY_1=42)])


def test_non_integer_value_is_rejected() -> None:
    row: dict[str, int] = one_row()
    row["BILL_AMT1"] = 12.5  # type: ignore[assignment]
    with pytest.raises(InputError, match="integer"):
        records_to_frame([row])


def test_decision_follows_the_artifact_threshold(artifact: Artifact) -> None:
    out = score(artifact, [one_row() for _ in range(5)])
    assert len(out) == 5
    for row in out:
        assert row["threshold"] == pytest.approx(round(artifact.threshold, 6))
        assert row["decision"] == ("review" if row["default_probability"] >= row["threshold"] else "approve")
        assert 0.0 <= row["default_probability"] <= 1.0
        assert row["model_version"].startswith("abcdef1-")


def test_load_artifact_roundtrip(tmp_path, artifact: Artifact) -> None:
    import joblib

    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": artifact.pipeline, "threshold": artifact.threshold,
                 "metadata": dict(artifact.metadata)}, path)
    loaded = load_artifact(path)
    assert loaded.threshold == pytest.approx(artifact.threshold)
    assert loaded.metadata["artifact_sha256"]


def test_predictions_are_identical_to_the_underlying_pipeline(artifact: Artifact) -> None:
    rows = [one_row(), one_row(LIMIT_BAL=30_000), one_row(PAY_AMT1=0)]
    expected = np.asarray(artifact.pipeline.predict_proba(records_to_frame(rows)))[:, 1]
    got = [r["default_probability"] for r in score(artifact, rows)]
    assert got == pytest.approx([round(float(p), 6) for p in expected])


def test_health_is_up_before_the_model_is(artifact: Artifact) -> None:
    app = create_app(artifact_path="does-not-exist.joblib")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert client.post("/predict", json={"records": [one_row()]}).status_code == 503


def test_predict_contract(artifact: Artifact) -> None:
    with TestClient(create_app(artifact=artifact)) as client:
        response = client.post("/predict", json={"records": [one_row()]},
                               headers={"x-request-id": "abc123"})
        assert response.status_code == 200
        assert response.headers["x-request-id"] == "abc123"
        body = response.json()
        assert body["request_id"] == "abc123"
        assert body["model"] == "logreg"
        assert set(body["predictions"][0]) == {
            "default_probability", "decision", "threshold", "model_version"}


def test_predict_rejects_protected_attributes_and_bad_batches(artifact: Artifact) -> None:
    with TestClient(create_app(artifact=artifact)) as client:
        row = one_row()
        row["AGE"] = 30
        assert client.post("/predict", json={"records": [row]}).status_code == 422
        assert client.post("/predict", json={"records": []}).status_code == 422
        assert client.post("/predict", json={"records": [one_row()] * (MAX_BATCH + 1)}).status_code == 422


def test_model_endpoint_exposes_provenance(artifact: Artifact) -> None:
    with TestClient(create_app(artifact=artifact)) as client:
        body = client.get("/model").json()
        assert body["model"] == "logreg"
        assert body["model_version"].startswith("abcdef1-")


def test_no_prediction_endpoint_exists_for_a_single_row() -> None:
    """Batch is the only shape; a second shape would be a second contract to keep in sync."""
    app = create_app(artifact_path="missing.joblib")
    paths = {route.path for route in app.routes}
    assert "/predict" in paths
    assert not any(p.startswith("/predict/") for p in paths)


def test_frame_dtypes_match_training() -> None:
    frame = records_to_frame([one_row()])
    assert isinstance(frame, pd.DataFrame)
    assert all(str(dtype) == "int64" for dtype in frame.dtypes)
