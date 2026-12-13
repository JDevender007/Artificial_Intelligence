"""Tests for the intent-routing serving path: artifact loading, validation and the HTTP contract."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from textclf.api import MAX_TEXTS, create_app
from textclf.baselines import build_tfidf_lr
from textclf.config import TfidfConfig
from textclf.serving import ArtifactError, InputError, IntentRouter, validate_text

LABELS = ["card_arrival", "lost_or_stolen_card", "top_up_failed", "verify_my_identity", "why_is_my_card_blocked"]
CORPUS = [
    ("my card has not arrived yet", 0),
    ("the new card never arrived", 0),
    ("where is my card it is late", 0),
    ("i lost my card yesterday", 1),
    ("someone stole my card", 1),
    ("my card was stolen from me", 1),
    ("top up failed on the app", 2),
    ("i cannot top up my account", 2),
    ("topping up keeps failing", 2),
    ("verify my identity please", 3),
    ("i need to verify my identity", 3),
    ("identity verification is stuck", 3),
    ("why is my card blocked", 4),
    ("you blocked my card", 4),
    ("my card is blocked for no reason", 4),
]


@pytest.fixture(scope="module")
def router() -> IntentRouter:
    cfg = TfidfConfig(char_ngrams=[], c_grid=[1.0], min_df=1, max_iter=1000)
    texts = [t for t, _ in CORPUS]
    y = np.array([c for _, c in CORPUS])
    pipeline = build_tfidf_lr(cfg, 1.0, 0).fit(texts, y)
    return IntentRouter(
        pipeline=pipeline,
        labels=list(LABELS),
        threshold=0.5,
        metadata={"git_sha": "abcdef1234", "created_utc": "2026-01-02T03:04:05Z",
                  "versions": {"scikit_learn": "0.0.1"}},
    )


def save(router: IntentRouter, path) -> None:
    joblib.dump({"pipeline": router.pipeline, "labels": router.labels, "threshold": router.threshold,
                 "metadata": router.metadata}, path)


def test_load_reports_a_missing_file_with_the_fix(tmp_path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        IntentRouter.load(tmp_path / "nope.joblib")


def test_load_rejects_a_bundle_without_the_required_keys(tmp_path) -> None:
    path = tmp_path / "bad.joblib"
    joblib.dump({"pipeline": None}, path)
    with pytest.raises(ArtifactError, match="not a serving bundle"):
        IntentRouter.load(path)


def test_load_rejects_a_label_count_mismatch(tmp_path, router: IntentRouter) -> None:
    path = tmp_path / "mismatch.joblib"
    joblib.dump({"pipeline": router.pipeline, "labels": router.labels[:2], "threshold": 0.5}, path)
    with pytest.raises(ArtifactError, match="classes"):
        IntentRouter.load(path)


def test_load_rejects_a_threshold_outside_the_open_unit_interval(tmp_path, router: IntentRouter) -> None:
    path = tmp_path / "bad_threshold.joblib"
    joblib.dump({"pipeline": router.pipeline, "labels": router.labels, "threshold": 1.0}, path)
    with pytest.raises(ArtifactError, match="threshold"):
        IntentRouter.load(path)


def test_load_round_trips_and_warns_on_an_sklearn_mismatch(tmp_path, router: IntentRouter) -> None:
    path = tmp_path / "ok.joblib"
    save(router, path)
    loaded = IntentRouter.load(path)
    assert loaded.labels == router.labels and loaded.threshold == 0.5
    assert loaded.metadata["artifact_sha256"]
    assert any("scikit_learn" in w for w in loaded.warnings())


def test_validate_text_normalises_and_rejects() -> None:
    assert validate_text("  why   is my card\nblocked ") == "why is my card blocked"
    with pytest.raises(InputError, match="empty"):
        validate_text("   ")
    with pytest.raises(InputError, match="limit"):
        validate_text("x" * 1001)
    with pytest.raises(InputError, match="string"):
        validate_text(7)  # type: ignore[arg-type]


def test_route_returns_ranked_alternatives_and_a_route(router: IntentRouter) -> None:
    out = router.route(["my card was stolen", "topping up failed again"], top_k=3)
    assert [len(r.alternatives) for r in out] == [3, 3]
    assert all(r.alternatives[0]["intent"] == r.intent for r in out)
    probs = [a["probability"] for a in out[0].alternatives]
    assert probs == sorted(probs, reverse=True)
    assert out[0].intent == "lost_or_stolen_card"
    assert out[1].intent == "top_up_failed"
    assert {r.route for r in out} <= {"auto", "human"}


def test_route_threshold_override_changes_the_route(router: IntentRouter) -> None:
    text = ["my card was stolen"]
    confidence = router.route(text)[0].confidence
    assert router.route(text, threshold=max(0.001, confidence - 0.01))[0].route == "auto"
    assert router.route(text, threshold=min(0.999, confidence + 0.01))[0].route == "human"


def test_route_rejects_empty_input_and_bad_threshold(router: IntentRouter) -> None:
    with pytest.raises(InputError, match="at least one"):
        router.route([])
    with pytest.raises(InputError, match="threshold"):
        router.route(["my card"], threshold=1.0)


def test_top_k_is_clamped_to_the_label_count(router: IntentRouter) -> None:
    assert len(router.route(["my card"], top_k=50)[0].alternatives) == len(LABELS)


def test_health_is_up_before_the_model_is() -> None:
    with TestClient(create_app(artifact_path="missing.joblib")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"texts": ["hi"]}).status_code == 503


def test_predict_contract(router: IntentRouter) -> None:
    with TestClient(create_app(router=router)) as client:
        response = client.post("/predict", json={"texts": ["my card was stolen"], "top_k": 2},
                               headers={"x-request-id": "req-4"})
        assert response.status_code == 200
        body = response.json()
        assert response.headers["x-request-id"] == "req-4"
        assert response.headers["x-model-version"].startswith("abcdef1-")
        assert body["threshold"] == 0.5
        row = body["predictions"][0]
        assert row["intent"] == "lost_or_stolen_card"
        assert len(row["alternatives"]) == 2
        assert row["route"] in {"auto", "human"}


def test_predict_echoes_a_threshold_override(router: IntentRouter) -> None:
    with TestClient(create_app(router=router)) as client:
        body = client.post("/predict", json={"texts": ["my card was stolen"], "threshold": 0.99}).json()
        assert body["threshold"] == 0.99
        assert body["predictions"][0]["route"] == "human"


def test_predict_rejects_bad_payloads(router: IntentRouter) -> None:
    with TestClient(create_app(router=router)) as client:
        assert client.post("/predict", json={"texts": []}).status_code == 422
        assert client.post("/predict", json={"texts": ["   "]}).status_code == 422
        assert client.post("/predict", json={"texts": ["x" * 1001]}).status_code == 422
        assert client.post("/predict", json={"texts": ["hi"], "top_k": 0}).status_code == 422
        assert client.post("/predict", json={"texts": ["hi"], "threshold": 1.0}).status_code == 422
        assert client.post("/predict", json={"texts": ["hi"], "extra": 1}).status_code == 422
        assert client.post("/predict", json={"texts": ["hi"] * (MAX_TEXTS + 1)}).status_code == 422


def test_model_endpoint_describes_the_router(router: IntentRouter) -> None:
    with TestClient(create_app(router=router)) as client:
        body = client.get("/model").json()
        assert body["n_labels"] == len(LABELS)
        assert body["labels"] == LABELS
        assert body["input"] == {"max_texts": MAX_TEXTS, "max_chars": 1000}
