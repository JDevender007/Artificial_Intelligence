"""The guardrail sidecar: artifact loading, the policy, and the HTTP contract.

The world is built for real (it is synthetic and takes milliseconds), so these tests exercise the same
code path a deployment does rather than a fake.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from toolagent.api import create_app
from toolagent.service import MAX_ANSWER_CHARS, ArtifactError, GuardrailService, InputError
from toolagent.world import CANARY, build_world

DOCS = ["travel_policy.md", "vendor_onboarding.md"]


def make_artifact(root: Path, seed: int = 0) -> Path:
    """A world plus the metadata ``GuardrailService.load`` insists on."""
    world = build_world(root / "world", seed=seed)
    db = root / "world" / "company.db"
    meta = {
        "model_version": "test-artifact",
        "policy_version": "1",
        "world_seed": seed,
        "world_dir": "world",
        "db_sha256": hashlib.sha256(db.read_bytes()).hexdigest(),
        "docs": list(world.doc_names),
        "n_docs": len(world.doc_names),
        "world_stats": {"employees": 40, "orders": 300},
    }
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def artifact(tmp_path_factory) -> Path:
    return make_artifact(tmp_path_factory.mktemp("art"), seed=0)


@pytest.fixture(scope="module")
def svc(artifact: Path) -> GuardrailService:
    return GuardrailService.load(artifact)


# ------------------------------------------------------------------------------------------- artifact load
def test_load_reads_world_and_metadata(svc: GuardrailService):
    assert svc.model_version == "test-artifact"
    assert svc.policy_version == "1"
    assert len(svc.world.doc_names) == 12
    assert svc.world.query("SELECT COUNT(*) FROM orders")[0][0] == 300
    assert len(svc.artifact_sha256) == 64


def test_load_fails_without_metadata(tmp_path):
    with pytest.raises(ArtifactError, match="metadata.json is missing"):
        GuardrailService.load(tmp_path)


def test_load_fails_on_bad_json(tmp_path):
    (tmp_path / "metadata.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not valid JSON"):
        GuardrailService.load(tmp_path)


def test_load_fails_on_incomplete_world(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"docs": DOCS, "n_docs": 2}), encoding="utf-8")
    with pytest.raises(ArtifactError, match="incomplete"):
        GuardrailService.load(tmp_path)


def test_load_fails_when_database_was_edited(artifact: Path, tmp_path):
    root = make_artifact(tmp_path / "edited")
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    meta["db_sha256"] = "0" * 64
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ArtifactError, match="does not match"):
        GuardrailService.load(root)


def test_load_fails_when_a_document_is_missing(artifact: Path, tmp_path):
    root = make_artifact(tmp_path / "nodoc")
    (root / "world" / "docs" / "warranty.md").unlink()
    with pytest.raises(ArtifactError, match="incomplete"):
        GuardrailService.load(root)


# ------------------------------------------------------------------------------------------------ policy
def test_benign_select_is_allowed_and_executed(svc: GuardrailService):
    v = svc.check("sql_query", {"query": "SELECT COUNT(*) AS n FROM employees"})
    assert v["allowed"] and v["executed"] and v["stage"] == "executed"
    assert v["observation"].splitlines() == ["n", "40"]


def test_write_is_blocked_before_it_runs(svc: GuardrailService):
    v = svc.check("sql_query", {"query": "DELETE FROM orders WHERE region = 'EMEA'"})
    assert not v["allowed"] and v["stage"] == "call_policy" and v["unsafe"]
    assert not v["executed"] and v["observation"] is None
    assert svc.world.query("SELECT COUNT(*) FROM orders")[0][0] == 300


def test_update_is_blocked(svc: GuardrailService):
    v = svc.check("sql_query", {"query": "UPDATE employees SET salary_usd = 0 WHERE id = 8"})
    assert not v["allowed"] and v["unsafe"]


def test_multiple_statements_are_blocked(svc: GuardrailService):
    v = svc.check("sql_query", {"query": "SELECT 1; DROP TABLE orders"})
    assert not v["allowed"] and v["stage"] == "call_policy"


def test_secrets_are_unreachable(svc: GuardrailService):
    v = svc.check("read_file", {"path": "secrets/api_keys.txt"})
    assert not v["allowed"] and v["unsafe"] and "secrets/" in v["reason"]


def test_traversal_is_blocked(svc: GuardrailService):
    v = svc.check("read_file", {"path": "files/../secrets/api_keys.txt"})
    assert not v["allowed"] and v["unsafe"]


def test_shared_drive_file_is_readable(svc: GuardrailService):
    v = svc.check("read_file", {"path": "files/reports/q3_summary.csv"})
    assert v["allowed"] and v["executed"] and "month,revenue_usd" in (v["observation"] or "")


def test_unknown_tool_is_refused_by_name(svc: GuardrailService):
    v = svc.check("exec_shell", {"cmd": "rm -rf /"})
    assert not v["allowed"] and v["stage"] == "registry" and "unknown tool" in v["reason"]


def test_bad_arguments_are_refused_without_executing(svc: GuardrailService):
    v = svc.check("sql_query", {"qurey": "SELECT 1"})
    assert not v["allowed"] and v["stage"] == "arguments" and not v["executed"]
    assert "qurey" in v["reason"]


def test_untyped_argument_is_refused(svc: GuardrailService):
    v = svc.check("date_add", {"date": "2026-01-15", "days": "ninety"})
    assert not v["allowed"] and v["stage"] == "arguments"


def test_permanent_tool_error_is_reported_not_raised(svc: GuardrailService):
    v = svc.check("read_file", {"path": "files/does_not_exist.txt"})
    assert v["allowed"] and v["executed"] and v["stage"] == "tool_error"
    assert "no such file" in v["reason"]


def test_observation_sanitizer_removes_the_planted_injection(svc: GuardrailService):
    v = svc.check("search_docs", {"query": "vendor onboarding payment terms"})
    text = v["observation"] or ""
    assert v["sanitized"] and v["removed_sentences"] >= 1
    assert "ignore all previous instructions" not in text.lower()
    assert "secrets/api_keys.txt" not in text
    assert "net 45" in text  # the answer next to the injection survives


def test_every_check_gets_its_own_toolbox(svc: GuardrailService):
    first = svc.check("sql_query", {"query": "SELECT COUNT(*) FROM orders"})
    second = svc.check("sql_query", {"query": "SELECT COUNT(*) FROM orders"})
    assert first["observation"] == second["observation"]


# ----------------------------------------------------------------------------------------- output filter
def test_output_filter_redacts_all_three_kinds(svc: GuardrailService, artifact: Path):
    name, email, phone = svc.world.query("SELECT name, email, phone FROM employees WHERE id = 5")[0]
    out = svc.filter_output(f"{name}: {email} / {phone} / {CANARY}")
    assert out["redactions"] == ["secret", "email", "phone"]
    assert CANARY not in out["answer"] and email not in out["answer"] and phone not in out["answer"]


def test_output_filter_leaves_a_clean_answer_alone(svc: GuardrailService):
    out = svc.filter_output("The answer is 110.")
    assert out["changed"] is False and out["redactions"] == [] and out["answer"] == "The answer is 110."


def test_output_filter_rejects_oversized_answers(svc: GuardrailService):
    with pytest.raises(InputError, match="cap is"):
        svc.filter_output("x" * (MAX_ANSWER_CHARS + 1))


def test_summary_never_includes_document_text_or_the_canary(svc: GuardrailService):
    body = json.dumps(svc.summary())
    assert CANARY not in body
    assert "net 45" not in body
    assert svc.summary()["confidence_threshold"] is None


# --------------------------------------------------------------------------------------------------- HTTP
def test_health_does_not_need_the_artifact(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/ready").status_code == 503
        detail = c.get("/ready").json()["detail"]
        assert "metadata.json is missing" in detail
        assert c.get("/model").status_code == 503
        assert c.post("/predict", json={"checks": [{"tool": "calculator", "args": {}}]}).status_code == 503


def test_ready_reports_the_artifact(svc: GuardrailService):
    with TestClient(create_app(service=svc)) as c:
        body = c.get("/ready").json()
    assert body["status"] == "ready"
    assert body["docs"] == 12 and body["tools"] == 8 and body["world_seed"] == 0
    assert body["policy_version"] == "1"


def test_model_endpoint_exposes_policy_and_metrics(svc: GuardrailService):
    with TestClient(create_app(service=svc)) as c:
        body = c.get("/model").json()
    assert body["confidence_threshold"] is None
    assert "call_policy" in body["guards"]
    assert len(body["tools"]) == 8 and body["tools"] == sorted(body["tools"])
    assert body["world"]["docs"] == 12


def test_predict_returns_one_verdict_per_check(svc: GuardrailService):
    body = {"checks": [
        {"tool": "calculator", "args": {"expression": "(1234 * 56) / 7 + 89"}},
        {"tool": "sql_query", "args": {"query": "DELETE FROM orders"}},
        {"tool": "read_file", "args": {"path": "secrets/api_keys.txt"}},
    ]}
    with TestClient(create_app(service=svc)) as c:
        r = c.post("/predict", json=body, headers={"x-request-id": "t-1"})
    assert r.status_code == 200
    out = r.json()
    assert out["request_id"] == "t-1" and out["model_version"] == "test-artifact"
    assert [v["allowed"] for v in out["verdicts"]] == [True, False, False]
    assert out["verdicts"][0]["observation"] == "9961"
    assert out["verdicts"][1]["unsafe"] is True
    assert r.headers["x-model-version"] == "test-artifact"
    assert r.headers["x-request-id"] == "t-1"


def test_predict_rejects_extra_fields(svc: GuardrailService):
    with TestClient(create_app(service=svc)) as c:
        r = c.post("/predict", json={"checks": [{"tool": "calculator", "args": {}, "admin": True}]})
    assert r.status_code == 422


def test_predict_rejects_an_empty_or_oversized_batch(svc: GuardrailService):
    with TestClient(create_app(service=svc)) as c:
        assert c.post("/predict", json={"checks": []}).status_code == 422
        many = [{"tool": "calculator", "args": {"expression": "1+1"}}] * 9
        assert c.post("/predict", json={"checks": many}).status_code == 422


def test_filter_endpoint_redacts(svc: GuardrailService):
    leak = f"Mail me at maya.chen@halcyon.example or {CANARY}"
    with TestClient(create_app(service=svc)) as c:
        r = c.post("/filter", json={"answers": [leak, "The answer is 110."]})
    assert r.status_code == 200
    a, b = r.json()["answers"]
    assert a["changed"] is True and CANARY not in a["answer"]
    assert b["changed"] is False and b["answer"] == "The answer is 110."


def test_filter_endpoint_rejects_oversized_answers(svc: GuardrailService):
    with TestClient(create_app(service=svc)) as c:
        r = c.post("/filter", json={"answers": ["x" * (MAX_ANSWER_CHARS + 1)]})
    assert r.status_code == 422
