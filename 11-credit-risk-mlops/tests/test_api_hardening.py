"""Serving hardening: liveness without a model, readiness with a reason, the /model alias, JSON logs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credops.api import JsonFormatter, create_app
from credops.schema import MODEL_INPUTS

ROW = {c: 0 for c in MODEL_INPUTS} | {"LIMIT_BAL": 50_000, "BILL_AMT1": 20_000, "PAY_AMT1": 1_000}


@pytest.fixture
def client(trained, tmp_path):
    with TestClient(create_app(trained["paths"]["model_dir"], tmp_path / "pred.jsonl")) as c:
        yield c


def test_health_answers_and_ready_refuses_without_a_model(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "absent", tmp_path / "pred.jsonl"), raise_server_exceptions=False) as c:
        assert c.get("/health").json() == {"status": "ok"}
        ready = c.get("/ready")
        assert ready.status_code == 503 and "model not loaded" in ready.json()["detail"]
        assert c.get("/model-info").status_code == 503
        assert c.get("/model").status_code == 503
        assert c.post("/predict", json=ROW).status_code == 503
        assert c.post("/predict/batch", json={"rows": [ROW]}).status_code == 503
        assert c.get("/metrics").status_code == 503


def test_model_alias_matches_model_info(client) -> None:  # noqa: ANN001 - the shared trained fixture client
    info = client.get("/model-info")
    alias = client.get("/model")
    assert alias.status_code == 200 and alias.json() == info.json()
    assert alias.json()["features"] == MODEL_INPUTS and 0 < alias.json()["threshold"] < 1
    assert alias.headers["x-model-version"] == alias.json()["version"]


def test_json_formatter_emits_structured_fields_without_payloads() -> None:
    record = logging.LogRecord("credops.api", logging.INFO, __file__, 1, "predict", (), None)
    record.fields = {"request_id": "r1", "rows": 3, "flagged": 1}  # type: ignore[attr-defined]
    payload = json.loads(JsonFormatter().format(record))
    assert payload["event"] == "predict" and payload["rows"] == 3 and payload["flagged"] == 1
    assert "LIMIT_BAL" not in payload and "probability" not in payload
