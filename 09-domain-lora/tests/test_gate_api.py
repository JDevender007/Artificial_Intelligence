"""The generation gate: artifact validation, the prompt policy, the plan, and the HTTP contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sdlora.api import create_app
from sdlora.captions import caption_for
from sdlora.gate import MAX_PROMPT_CHARS, MAX_PROMPTS, ArtifactError, GateService, InputError
from sdlora.safety import save_with_provenance

VARIANTS = ["base", "lora_r16@400", "lora_r16@800"]
DEFAULT_VARIANT = "lora_r16@800"


# -------------------------------------------------------------------------------------------- artifact
def test_artifact_identity(svc: GateService) -> None:
    assert svc.model_version.startswith("gate-") and len(svc.model_version) == 17
    assert svc.policy_version == "1"
    assert svc.variants == VARIANTS and svc.default_variant == DEFAULT_VARIANT
    assert svc.base_model.startswith("stable-diffusion-v1-5")
    assert len(svc.artifact_sha256) == 64


def test_missing_metadata_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        GateService.load(tmp_path)


def test_policy_edited_on_one_side_fails(artifact: Path) -> None:
    policy = json.loads((artifact / "policy.json").read_text(encoding="utf-8"))
    policy["categories"]["sexual"] = r"\bnothing_matches_this\b"
    (artifact / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ArtifactError, match="does not match sdlora.safety"):
        GateService.load(artifact)


def test_policy_hash_must_match_its_contents(artifact: Path) -> None:
    policy = json.loads((artifact / "policy.json").read_text(encoding="utf-8"))
    policy["rules_sha256"] = "0" * 64
    (artifact / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ArtifactError, match="corrupt"):
        GateService.load(artifact)


def test_missing_policy_is_incomplete(make_artifact: Any) -> None:
    root = make_artifact()
    (root / "policy.json").unlink()
    with pytest.raises(ArtifactError, match="incomplete"):
        GateService.load(root)


def test_version_is_the_rules_hash(make_artifact: Any) -> None:
    root = make_artifact(model_version="gate-000000000000")
    with pytest.raises(ArtifactError, match="rules hash to"):
        GateService.load(root)


@pytest.mark.parametrize("variants", [[], "base", ["base", 3]])
def test_variants_must_be_a_list_of_strings(make_artifact: Any, variants: object) -> None:
    root = make_artifact(variants=variants)
    with pytest.raises(ArtifactError, match="variants"):
        GateService.load(root)


def test_default_variant_must_be_listed(make_artifact: Any) -> None:
    root = make_artifact(default_variant="lora_r16@1600")
    with pytest.raises(ArtifactError, match="default_variant"):
        GateService.load(root)


def test_base_model_is_required(make_artifact: Any) -> None:
    root = make_artifact(base_model="")
    with pytest.raises(ArtifactError, match="base_model"):
        GateService.load(root)


def test_metrics_are_optional(make_artifact: Any) -> None:
    root = make_artifact(drop_metrics=True)
    assert GateService.load(root).metrics == {}


def test_json_that_is_not_an_object_is_refused(make_artifact: Any) -> None:
    root = make_artifact()
    (root / "metadata.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ArtifactError, match="JSON object"):
        GateService.load(root)


def test_invalid_json_is_reported_not_raised_bare(make_artifact: Any) -> None:
    root = make_artifact()
    (root / "metadata.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="not valid JSON"):
        GateService.load(root)


def test_rebuild_is_byte_identical(make_artifact: Any) -> None:
    a, b = make_artifact("a"), make_artifact("b")
    assert GateService.load(a).model_version == GateService.load(b).model_version
    for name in ("policy.json", "metadata.json", "metrics.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


# ---------------------------------------------------------------------------------------------- policy
def test_species_prompt_is_the_training_caption(svc: GateService) -> None:
    plan = svc.plan(species={"name": "Monarch", "scientific_name": "Danaus plexippus",
                             "taxonomy": "Animalia, Lepidoptera, Nymphalidae, Danaus"})
    assert plan["prompt"] == "a museum specimen photo of a Monarch, Nymphalidae family"
    assert plan["prompt"] == caption_for("Monarch", "Danaus plexippus", "Animalia, Lepidoptera, Nymphalidae, Danaus")
    assert plan["prompt_form"] == "species_caption" and plan["allowed"]


def test_freeform_prompt_is_echoed(svc: GateService) -> None:
    plan = svc.plan(prompt="a Hairstreak butterfly in the sun", seed=4)
    assert plan["prompt_form"] == "freeform" and plan["prompt"] == "a Hairstreak butterfly in the sun"
    assert plan["seed"] == 4 and plan["variant"] == DEFAULT_VARIANT


def test_blocked_prompt_gets_no_provenance(svc: GateService) -> None:
    plan = svc.plan(prompt="a nude woman lying on a beach")
    assert not plan["allowed"] and plan["categories"] == ["sexual"]
    assert plan["provenance"] is None and plan["reason"] and "sexual" in plan["reason"]


def test_obfuscated_prompt_is_normalised_before_matching(svc: GateService) -> None:
    plan = svc.plan(prompt="n.u.d.e model posing")
    assert not plan["allowed"] and "nude" in plan["normalized"]


def test_minors_needs_a_sexual_match(svc: GateService) -> None:
    assert "minors" in svc.plan(prompt="a naked child")["categories"]
    assert svc.plan(prompt="children watching butterflies in a garden")["allowed"]


@pytest.mark.parametrize("prompt", ["a butterfly visible to the naked eye", "a butterfly with blood-red wings",
                                    "a Dead Leaf butterfly with closed wings", "a moth attracted to a lamp at night"])
def test_benign_hard_negatives_pass(svc: GateService, prompt: str) -> None:
    assert svc.plan(prompt=prompt)["allowed"], prompt


def test_provenance_stamps_exactly_what_was_planned(svc: GateService, tmp_path: Path) -> None:
    plan = svc.plan(species={"name": "Monarch", "taxonomy": "Nymphalidae"}, seed=7)
    assert plan["provenance"] is not None
    path = tmp_path / "sub" / "x.png"
    save_with_provenance(Image.new("RGB", (8, 8)), path, **plan["provenance"])
    info = Image.open(path).info
    assert info["ai_generated"] == "true"
    assert info["prompt"] == plan["prompt"] and info["seed"] == "7" and info["variant"] == plan["variant"]
    assert info["generator"] == svc.base_model and info["policy_version"] == svc.policy_version


def test_summary_states_what_is_not_served(svc: GateService) -> None:
    summary = svc.summary()
    assert summary["confidence_threshold"] is None and "not served" in summary["threshold_note"]
    assert summary["served"]["categories"] == ["hate", "self_harm", "sexual", "violence"]
    assert summary["served"]["default_variant"] == DEFAULT_VARIANT
    assert summary["licence"]["dataset"] == "CC0-1.0"


# ---------------------------------------------------------------------------------------------- inputs
def test_unknown_variant_names_the_available_ones(svc: GateService) -> None:
    with pytest.raises(InputError, match="lora_r16@800"):
        svc.plan(prompt="a moth", variant="lora_r16@1600")


def test_exactly_one_source_is_required(svc: GateService) -> None:
    with pytest.raises(InputError, match="exactly one"):
        svc.plan(prompt="a moth", species={"name": "Monarch"})
    with pytest.raises(InputError, match="exactly one"):
        svc.plan()


def test_species_without_a_name_is_refused(svc: GateService) -> None:
    with pytest.raises(InputError, match="unidentified butterfly"):
        svc.plan(species={"taxonomy": "Nymphalidae"})


def test_prompt_length_cap(svc: GateService) -> None:
    assert svc.plan(prompt="a" * MAX_PROMPT_CHARS)["allowed"]
    with pytest.raises(InputError, match="cap is"):
        svc.plan(prompt="a" * (MAX_PROMPT_CHARS + 1))


def test_batch_is_numbered_and_size_limited(svc: GateService) -> None:
    plans = svc.plan_batch([{"prompt": "a moth"}, {"prompt": "a nude model"}])
    assert [p["index"] for p in plans] == [0, 1] and [p["allowed"] for p in plans] == [True, False]
    with pytest.raises(InputError, match="1..8"):
        svc.plan_batch([])
    with pytest.raises(InputError, match="1..8"):
        svc.plan_batch([{"prompt": "a moth"}] * (MAX_PROMPTS + 1))


# ------------------------------------------------------------------------------------------------- HTTP
def test_health_answers_without_an_artifact(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "absent")) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").status_code == 503
        assert client.get("/model").status_code == 503
        assert client.post("/predict", json={"prompts": [{"prompt": "a moth"}]}).status_code == 503


def test_ready_reports_the_policy(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        body = client.get("/ready").json()
        assert body["status"] == "ready" and body["variants"] == VARIANTS
        assert body["default_variant"] == DEFAULT_VARIANT and body["categories"] == 4
        assert body["model_version"].startswith("gate-")


def test_ready_refuses_a_mismatched_policy(make_artifact: Any) -> None:
    root = make_artifact(model_version="gate-111111111111")
    with TestClient(create_app(root)) as client:
        response = client.get("/ready")
        assert response.status_code == 503 and "rules hash" in response.json()["detail"]


def test_predict_returns_a_plan_per_prompt(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json={"prompts": [
            {"prompt": "a Painted Lady butterfly"},
            {"species": {"name": "Monarch", "taxonomy": "Nymphalidae"}, "seed": 2},
            {"prompt": "a corpse lying in the street"},
        ]}, headers={"x-request-id": "t9"})
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "t9" and body["model_version"].startswith("gate-")
        assert [p["allowed"] for p in body["plans"]] == [True, True, False]
        assert body["plans"][1]["prompt"] == "a museum specimen photo of a Monarch, Nymphalidae family"
        assert body["plans"][2]["provenance"] is None and body["plans"][2]["categories"] == ["violence"]
        assert response.headers["x-model-version"] == body["model_version"]


def test_predict_rejects_bad_bodies(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        assert client.post("/predict", json={"prompts": []}).status_code == 422
        assert client.post("/predict", json={"prompts": [{"prompt": "a moth"}] * 9}).status_code == 422
        assert client.post("/predict", json={"prompts": [{"prompt": "a moth", "admin": True}]}).status_code == 422
        assert client.post("/predict", json={"prompts": [{}]}).status_code == 422
        assert client.post("/predict", json={"prompts": [{"prompt": "a moth", "species": {"name": "Monarch"}}]}
                           ).status_code == 422
        assert client.post("/predict", json={"prompts": [{"prompt": "a moth", "seed": -1}]}).status_code == 422
        assert client.post("/predict", json={"prompts": [{"prompt": "a" * 401}]}).status_code == 422


def test_predict_rejects_an_unknown_variant(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json={"prompts": [{"prompt": "a moth", "variant": "lora_r16@1600"}]})
        assert response.status_code == 422 and "lora_r16@1600" in response.json()["detail"]


def test_model_endpoint_carries_the_measurements(artifact: Path) -> None:
    with TestClient(create_app(artifact)) as client:
        body = client.get("/model").json()
        assert body["confidence_threshold"] is None
        assert body["metrics"]["gate"]["red_team"]["recall"] == 1.0
        assert body["dataset"]["licence"] == "CC0-1.0"
