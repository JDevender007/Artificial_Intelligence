"""The inventory policy service: artifact validation, order decisions, simulation, and the HTTP contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rlinv.api import create_app
from rlinv.envs import InventoryParams
from rlinv.evaluate import evaluate_policy, mean_score, run_episode
from rlinv.heuristics import FACTORIES, dow_levels
from rlinv.service import (
    DEFAULT_POLICY,
    MAX_STATES,
    POLICY_VERSION,
    ArtifactError,
    InputError,
    InventoryPolicyService,
    policy_digest,
)

POLICY_PARAMS: dict[str, dict[str, Any]] = {
    "base_stock": {"S": 50},
    "sS": {"s": 38, "S": 70},
    "dow_sS": {"q": 0.8, "batch": 35},
}


def write_artifact(root: Path, *, drop_metrics: bool = False, **policy_overrides: Any) -> Path:
    """Write policy.json / metadata.json / metrics.json as the exporter does."""
    params = InventoryParams()
    policies: dict[str, Any] = {}
    for name, tuned in POLICY_PARAMS.items():
        spec: dict[str, Any] = {"params": dict(tuned)}
        if name == "dow_sS":
            spec["levels"] = [float(v) for v in dow_levels(params, float(tuned["q"]))]
        policies[name] = spec
    policy: dict[str, Any] = {
        "policy_version": POLICY_VERSION,
        "env_id": "Inventory-v0",
        "env": params.to_dict(),
        "policies": policies,
        "default_policy": DEFAULT_POLICY,
    }
    policy.update(policy_overrides.get("policy", {}))
    digest = policy_digest({k: v for k, v in policy.items() if k != "policy_sha256"})
    policy["policy_sha256"] = digest
    root.mkdir(parents=True, exist_ok=True)
    (root / "policy.json").write_text(json.dumps(policy, sort_keys=True), encoding="utf-8")
    metadata: dict[str, Any] = {
        "model_version": f"policy-{digest[:12]}",
        "policy_version": POLICY_VERSION,
        "policy_sha256": digest,
        "env_id": "Inventory-v0",
        "policies": sorted(POLICY_PARAMS),
        "default_policy": DEFAULT_POLICY,
        "max_states": MAX_STATES,
    }
    metadata.update(policy_overrides.get("metadata", {}))
    (root / "metadata.json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    if not drop_metrics:
        (root / "metrics.json").write_text(json.dumps({"served": {"policies": {}}}), encoding="utf-8")
    return root


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    return write_artifact(tmp_path / "artifacts")


@pytest.fixture
def svc(artifact: Path) -> InventoryPolicyService:
    return InventoryPolicyService.load(artifact)


# -------------------------------------------------------------------------------------------- artifact
def test_artifact_identity(svc: InventoryPolicyService) -> None:
    assert svc.model_version.startswith("policy-") and len(svc.model_version) == 19
    assert svc.policy_version == "1" and svc.default_policy == "dow_sS"
    assert sorted(svc.policies) == ["base_stock", "dow_sS", "sS"]
    assert svc.env_params.horizon == 91 and svc.env_params.lead_time == 2
    assert len(svc.artifact_sha256) == 64


def test_missing_metadata_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        InventoryPolicyService.load(tmp_path)


def test_missing_policy_is_incomplete(tmp_path: Path) -> None:
    write_artifact(tmp_path)
    (tmp_path / "policy.json").unlink()
    with pytest.raises(ArtifactError, match="incomplete"):
        InventoryPolicyService.load(tmp_path)


def test_policy_hash_must_match_its_contents(artifact: Path) -> None:
    policy = json.loads((artifact / "policy.json").read_text(encoding="utf-8"))
    policy["policy_sha256"] = "0" * 64
    (artifact / "policy.json").write_text(json.dumps(policy, sort_keys=True), encoding="utf-8")
    with pytest.raises(ArtifactError, match="corrupt"):
        InventoryPolicyService.load(artifact)


def test_version_is_the_policy_hash(tmp_path: Path) -> None:
    write_artifact(tmp_path, metadata={"model_version": "policy-000000000000"})
    with pytest.raises(ArtifactError, match="hashes to"):
        InventoryPolicyService.load(tmp_path)


def test_tampered_weekday_levels_are_refused(tmp_path: Path) -> None:
    write_artifact(tmp_path)
    policy = json.loads((tmp_path / "policy.json").read_text(encoding="utf-8"))
    policy["policies"]["dow_sS"]["levels"][5] = 1.0  # Saturday reorder point, edited by hand
    policy["policy_sha256"] = policy_digest({k: v for k, v in policy.items() if k != "policy_sha256"})
    (tmp_path / "policy.json").write_text(json.dumps(policy, sort_keys=True), encoding="utf-8")
    (tmp_path / "metadata.json").write_text(json.dumps({
        **json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8")),
        "model_version": f"policy-{policy['policy_sha256'][:12]}",
        "policy_sha256": policy["policy_sha256"],
    }, sort_keys=True), encoding="utf-8")
    with pytest.raises(ArtifactError, match="levels"):
        InventoryPolicyService.load(tmp_path)


def test_unknown_policy_in_artifact_is_refused(tmp_path: Path) -> None:
    write_artifact(tmp_path, policy={"policies": {"ppo": {"params": {}}}})
    with pytest.raises(ArtifactError, match="unknown policy"):
        InventoryPolicyService.load(tmp_path)


def test_default_must_be_a_served_policy(tmp_path: Path) -> None:
    write_artifact(tmp_path, policy={"default_policy": "scratch_dqn"})
    with pytest.raises(ArtifactError, match="default_policy"):
        InventoryPolicyService.load(tmp_path)


def test_metrics_are_optional(tmp_path: Path) -> None:
    write_artifact(tmp_path, drop_metrics=True)
    assert InventoryPolicyService.load(tmp_path).metrics == {}


def test_invalid_json_is_reported_not_raised_bare(tmp_path: Path) -> None:
    write_artifact(tmp_path)
    (tmp_path / "metadata.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not valid JSON"):
        InventoryPolicyService.load(tmp_path)


def test_rebuild_is_byte_identical(tmp_path: Path) -> None:
    a, b = write_artifact(tmp_path / "a"), write_artifact(tmp_path / "b")
    assert InventoryPolicyService.load(a).model_version == InventoryPolicyService.load(b).model_version
    for name in ("policy.json", "metadata.json", "metrics.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


# ------------------------------------------------------------------------------------------------- act
def test_dow_policy_sees_the_weekend_peak(svc: InventoryPolicyService) -> None:
    # Same position (35): above Monday's reorder point (28) but below Friday's (46),
    # the highest 3-day demand window of the week.
    monday = svc.act(on_hand=35, pipeline=[0, 0], weekday=0)
    saturday = svc.act(on_hand=35, pipeline=[0, 0], weekday=4)
    assert monday["order_qty"] == 0 and monday["reorder_point"] == 28.0
    assert saturday["order_qty"] > 0 and saturday["reorder_point"] == 46.0
    assert saturday["order_up_to"] == 81.0 and saturday["position"] == 35


def test_base_stock_orders_up_to_s_every_day(svc: InventoryPolicyService) -> None:
    answer = svc.act(on_hand=10, pipeline=[10, 10], weekday=2, policy_name="base_stock")
    assert answer["position"] == 30 and answer["order_up_to"] == 50.0
    assert answer["order_qty"] == 20  # nearest allowed size to 50 - 30
    assert answer["reorder_point"] is None


def test_ss_holds_when_position_is_above_s(svc: InventoryPolicyService) -> None:
    assert svc.act(on_hand=40, pipeline=[0, 0], weekday=3, policy_name="sS")["order_qty"] == 0
    answer = svc.act(on_hand=10, pipeline=[0, 0], weekday=3, policy_name="sS")
    assert answer["order_qty"] == 40 and answer["reorder_point"] == 38.0 and answer["order_up_to"] == 70.0


def test_act_matches_the_experiment_factory(svc: InventoryPolicyService) -> None:
    from rlinv.envs import InventoryEnv, InventoryState

    env = InventoryEnv()
    env.state = InventoryState(on_hand=12, pipeline=[5, 15], weekday=5, t=40)
    expected = FACTORIES["dow_sS"](**POLICY_PARAMS["dow_sS"])(env._obs(), env)
    got = svc.act(on_hand=12, pipeline=[5, 15], weekday=5)
    assert got["action"] == expected and got["order_qty"] == svc.env_params.order_sizes[expected]


def test_unknown_policy_names_the_served_ones(svc: InventoryPolicyService) -> None:
    with pytest.raises(InputError, match="dow_sS"):
        svc.act(on_hand=0, pipeline=[0, 0], weekday=0, policy_name="sb3_ppo")


@pytest.mark.parametrize(("state", "match"), [
    ({"on_hand": -1, "pipeline": [0, 0], "weekday": 0}, "on_hand"),
    ({"on_hand": 0, "pipeline": [0], "weekday": 0}, "pipeline"),
    ({"on_hand": 0, "pipeline": [0, -5], "weekday": 0}, "pipeline"),
    ({"on_hand": 0, "pipeline": [0, 0], "weekday": 7}, "weekday"),
    ({"on_hand": 0, "pipeline": [0, 0], "weekday": -1}, "weekday"),
])
def test_malformed_states_are_refused(svc: InventoryPolicyService, state: dict[str, Any], match: str) -> None:
    with pytest.raises(InputError, match=match):
        svc.act(**state)


def test_batch_is_numbered_and_size_limited(svc: InventoryPolicyService) -> None:
    answers = svc.act_batch([
        {"on_hand": 0, "pipeline": [0, 0], "weekday": 5},
        {"on_hand": 60, "pipeline": [0, 0], "weekday": 5, "policy": "sS"},
    ])
    assert [a["index"] for a in answers] == [0, 1]
    assert answers[0]["order_qty"] > 0 and answers[1]["order_qty"] == 0
    with pytest.raises(InputError, match="1..16"):
        svc.act_batch([])
    with pytest.raises(InputError, match="1..16"):
        svc.act_batch([{"on_hand": 0, "pipeline": [0, 0], "weekday": 0}] * (MAX_STATES + 1))


# ------------------------------------------------------------------------------------------- simulate
def test_simulation_is_deterministic_and_matches_run_episode(svc: InventoryPolicyService) -> None:
    first = svc.simulate(seed=100_000)
    second = svc.simulate(seed=100_000)
    assert first["profit"] == second["profit"] and first["orders"] == second["orders"]
    assert first["days"] == 91 and first["policy"] == "dow_sS"

    from rlinv.envs import make_env

    env = make_env("Inventory-v0")
    try:
        expected = run_episode(env, FACTORIES["dow_sS"](**POLICY_PARAMS["dow_sS"]), 100_000)
    finally:
        env.close()
    assert abs(first["profit"] - expected["score"]) < 1e-9
    assert 0.0 < (first["fill_rate"] or 0.0) <= 1.0


def test_evaluate_seeds_reproduces_the_committed_means(svc: InventoryPolicyService) -> None:
    seeds = list(range(100_000, 100_050))
    for name, params in POLICY_PARAMS.items():
        expected = mean_score(evaluate_policy("Inventory-v0", FACTORIES[name](**params), seeds))
        got = svc.evaluate_seeds(name, seeds)
        assert abs(got["mean_profit"] - expected) < 1e-6, name
        assert got["n_episodes"] == 50


def test_simulate_rejects_a_bad_seed(svc: InventoryPolicyService) -> None:
    with pytest.raises(InputError, match="seed"):
        svc.simulate(seed=-1)  # type: ignore[arg-type]


def test_summary_states_what_is_not_served(svc: InventoryPolicyService) -> None:
    summary = svc.summary()
    assert summary["confidence_threshold"] is None
    assert "not served" in summary["not_served"] and "sb3" not in summary["served"]["policies"]
    assert summary["served"]["policies"]["dow_sS"]["params"] == {"q": 0.8, "batch": 35}
    assert summary["served"]["policies"]["dow_sS"]["weekday_reorder_points"] == [28.0, 31.0, 36.0, 43.0, 46.0, 41.0, 32.0]


# ------------------------------------------------------------------------------------------------- HTTP
def test_health_answers_without_an_artifact(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "absent")) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").status_code == 503
        assert client.get("/model").status_code == 503
        assert client.post("/predict", json={"states": [{"on_hand": 0, "pipeline": [0, 0], "weekday": 0}]}
                           ).status_code == 503


def test_ready_reports_the_policies(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        body = client.get("/ready").json()
        assert body["status"] == "ready" and body["default_policy"] == "dow_sS"
        assert body["policies"] == ["base_stock", "dow_sS", "sS"]
        assert body["horizon"] == 91 and body["lead_time"] == 2
        assert body["model_version"].startswith("policy-")


def test_ready_refuses_a_mismatched_policy(tmp_path: Path) -> None:
    write_artifact(tmp_path, metadata={"model_version": "policy-111111111111"})
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/ready")
        assert response.status_code == 503 and "hashes to" in response.json()["detail"]


def test_predict_returns_an_order_per_state(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json={"states": [
            {"on_hand": 35, "pipeline": [0, 0], "weekday": 0},
            {"on_hand": 35, "pipeline": [0, 0], "weekday": 4},
            {"on_hand": 10, "pipeline": [10, 10], "weekday": 2, "policy": "base_stock"},
        ]}, headers={"x-request-id": "t10"})
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "t10"
        assert [a["order_qty"] for a in body["actions"]] == [0, 40, 20]
        assert body["actions"][1]["reorder_point"] == 46.0
        assert response.headers["x-model-version"] == body["model_version"]


def test_predict_rejects_bad_bodies(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        good = {"on_hand": 0, "pipeline": [0, 0], "weekday": 0}
        assert client.post("/predict", json={"states": []}).status_code == 422
        assert client.post("/predict", json={"states": [good] * 17}).status_code == 422
        assert client.post("/predict", json={"states": [{**good, "rush": True}]}).status_code == 422
        assert client.post("/predict", json={"states": [{**good, "weekday": 7}]}).status_code == 422
        assert client.post("/predict", json={"states": [{**good, "on_hand": -1}]}).status_code == 422
        assert client.post("/predict", json={"states": [{**good, "pipeline": [0]}]}).status_code == 422


def test_predict_rejects_an_unknown_policy(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json={"states": [
            {"on_hand": 0, "pipeline": [0, 0], "weekday": 0, "policy": "sb3_ppo"}]})
        assert response.status_code == 422 and "sb3_ppo" in response.json()["detail"]


def test_simulate_returns_episode_outcomes(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        response = client.post("/simulate", json={"episodes": [
            {"seed": 100000}, {"seed": 100001, "policy": "sS"}]})
        assert response.status_code == 200
        episodes = response.json()["episodes"]
        assert [e["days"] for e in episodes] == [91, 91]
        assert episodes[0]["policy"] == "dow_sS" and episodes[0]["orders"] > 0
        assert all(e["profit"] > 0 for e in episodes)
        assert client.post("/simulate", json={"episodes": [{"seed": -1}]}).status_code == 422
        assert client.post("/simulate", json={"episodes": []}).status_code == 422


def test_model_endpoint_carries_the_parameters(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        body = client.get("/model").json()
        assert body["confidence_threshold"] is None
        assert body["served"]["policies"]["base_stock"]["params"] == {"S": 50}
        assert body["env"]["lead_time"] == 2
