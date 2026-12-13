"""Serving-path tests: artifact validation, the confidence gate, the quote reader and the HTTP layer.

Everything runs on the synthetic SQuAD-format corpus (12 invented countries), so no download and no
GPU: the artifact is written to a temp dir and served exactly as the API serves the real one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ragqa.api import create_app
from ragqa.chunking import make_chunks
from ragqa.config import DataConfig
from ragqa.data import build_dataset
from ragqa.serving import (
    MAX_QUESTION_CHARS,
    ArtifactError,
    ExtractiveReader,
    InputError,
    RagService,
    sentences,
    standout,
)


def write_artifact(directory: Path, threshold: float = 0.0, method: str = "bm25", k_context: int = 5) -> Path:
    cfg = DataConfig(raw_dir=str(directory / "raw"), synthetic=True, synthetic_articles=12,
                     n_val_articles=8, n_val_questions=20, n_test_questions=20, n_train_examples=10, split_seed=0)
    ds = build_dataset(cfg)
    chunks = make_chunks(ds.dev_articles, "window", 40, 10)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chunks.json").write_text(json.dumps(
        [{"cid": c.cid, "article": c.article, "start": c.start, "end": c.end, "text": c.text} for c in chunks]),
        encoding="utf-8")
    (directory / "config.json").write_text(json.dumps({
        "chunker": "window", "window_words": 40, "window_overlap": 10, "n_chunks": len(chunks),
        "method": method, "k_context": k_context, "ks": [1, 5, 20], "pool": 20,
        "standout_threshold": threshold}), encoding="utf-8")
    (directory / "data_summary.json").write_text(json.dumps(ds.summary), encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps({
        "created_utc": "2026-01-02T03:04:05Z", "git_sha": "0123456789abcdef"}), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def fake_artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_artifact(tmp_path_factory.mktemp("serving"))


@pytest.fixture(scope="module")
def service(fake_artifact: Path) -> RagService:
    return RagService(fake_artifact)


# ---------------------------------------------------------------- the statistic and the reader


def test_standout_is_best_above_the_pool_mean_in_sigmas():
    scores = np.array([10.0, 3.0, 2.0, 1.0])
    rest = np.array([3.0, 2.0, 1.0])
    assert standout(scores, pool=4) == pytest.approx((10.0 - rest.mean()) / rest.std())


def test_standout_is_zero_when_there_is_nothing_to_measure():
    assert standout(np.zeros(5)) == 0.0
    assert standout(np.array([4.0])) == 0.0
    assert standout(np.array([])) == 0.0
    assert standout(np.array([np.nan, 1.0])) == 0.0


def test_sentences_splits_on_punctuation_and_paragraph_breaks():
    assert sentences("One. Two! Three?\n\nFour") == ["One.", "Two!", "Three?", "Four"]
    assert sentences("   ") == []


def test_reader_picks_the_sentence_with_most_question_terms():
    from ragqa.serving import Passage

    passages = [Passage(1, 0, "A", "The capital is Zoria. It rains a lot.", 0, 40, 1.0),
                Passage(2, 1, "B", "Zoria has a river named Vim.", 0, 30, 0.9)]
    got = ExtractiveReader().read("Which river runs through Zoria?", passages)
    assert got is not None
    i, text = got
    assert i == 1 and text == "Zoria has a river named Vim."


def test_reader_returns_none_when_nothing_overlaps():
    from ragqa.serving import Passage

    passages = [Passage(1, 0, "A", "Deserts are dry.", 0, 17, 1.0)]
    assert ExtractiveReader().read("Zorbax quux", passages) is None
    assert ExtractiveReader().read("", passages) is None


def test_reader_truncates_a_long_sentence():
    from ragqa.serving import Passage

    text = " ".join(["alpha"] + ["filler"] * 60)
    got = ExtractiveReader(max_tokens=10).read("alpha", [Passage(1, 0, "A", text, 0, len(text), 1.0)])
    assert got is not None and len(got[1].split()) == 10


# ---------------------------------------------------------------- artifact validation


def test_missing_artifact_says_how_to_build_it(tmp_path: Path):
    with pytest.raises(ArtifactError, match="export_model"):
        RagService(tmp_path / "nope")


def test_empty_or_malformed_chunks_are_rejected(tmp_path: Path):
    write_artifact(tmp_path)
    (tmp_path / "chunks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ArtifactError, match="empty"):
        RagService(tmp_path)
    (tmp_path / "chunks.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="chunks.json"):
        RagService(tmp_path)


def test_incomplete_config_is_rejected(tmp_path: Path):
    write_artifact(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    del cfg["standout_threshold"]
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ArtifactError, match="incomplete"):
        RagService(tmp_path)


def test_only_bm25_artifacts_are_served(tmp_path: Path):
    write_artifact(tmp_path, method="dense")
    with pytest.raises(ArtifactError, match="only serves bm25"):
        RagService(tmp_path)


def test_k_context_outside_the_api_range_is_rejected(tmp_path: Path):
    write_artifact(tmp_path, k_context=99)
    with pytest.raises(ArtifactError, match="k_context"):
        RagService(tmp_path)


# ---------------------------------------------------------------- input validation and retrieval


@pytest.mark.parametrize("question", ["", "   ", "x" * (MAX_QUESTION_CHARS + 1), "!!! ???"])
def test_bad_questions_raise_input_error(service: RagService, question: str):
    with pytest.raises(InputError):
        service.validate_question(question)


def test_question_whitespace_is_normalised(service: RagService):
    assert service.validate_question("  Who   wrote\nDune? ") == "Who wrote Dune?"


def test_retrieve_returns_ranked_passages(service: RagService):
    ps = service.retrieve("What is the capital of Zorvia?", k=3)
    assert [p.rank for p in ps] == [1, 2, 3]
    assert len({p.cid for p in ps}) == 3
    assert ps[0].score >= ps[1].score >= ps[2].score


def test_retrieve_rejects_k_outside_bounds(service: RagService):
    for k in (0, 21):
        with pytest.raises(InputError, match="k must be"):
            service.retrieve("anything", k=k)


def test_retrieve_caps_k_at_the_corpus_size(fake_artifact: Path):
    svc = RagService(fake_artifact)
    assert len(svc.retrieve("anything", k=20)) == 20
    svc.chunks = svc.chunks[:2]  # a tiny corpus must not crash
    svc.bm25 = svc.bm25.__class__().fit([c.index_text for c in svc.chunks])
    assert len(svc.retrieve("anything", k=20)) == 2


def test_model_version_uses_the_artifact_metadata(service: RagService):
    assert service.model_version == "0123456-20260102T030405Z"
    service.metadata = {}
    assert service.model_version.startswith("sha-")
    assert len(service.artifact_sha256) == 64


# ---------------------------------------------------------------- the gate


def test_gate_abstains_below_the_threshold(tmp_path: Path):
    svc = RagService(write_artifact(tmp_path, threshold=1e9))
    out = svc.answer("What is the capital of Zorvia?")
    assert out["abstained"] is True and out["answer"] is None
    assert out["citations"] == []
    assert "standout" in out["reason"] and out["threshold"] == 1e9
    assert out["passages"]  # the evidence is still returned


def test_answer_quotes_a_cited_sentence(service: RagService):
    out = service.answer("What is the capital of Zorvia?", k=5)
    assert out["abstained"] is False
    assert out["answer"] and out["citations"] and out["reason"] == "quoted from the cited passage"
    cite = out["citations"][0]
    passage = next(p for p in out["passages"] if p["rank"] == cite["rank"])
    assert cite["cid"] == passage["cid"]
    assert out["answer"].split()[0] in passage["text"]  # the quote came from the passage it cites
    assert out["reader"].startswith("sentence-level")


def test_gate_abstains_when_the_passages_share_no_terms(service: RagService):
    out = service.answer("zzzz qqqq xxxx")
    assert out["abstained"] is True and out["answer"] is None


# ---------------------------------------------------------------- HTTP layer


def test_health_is_liveness_only_and_ready_refuses_without_an_artifact(tmp_path: Path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(tmp_path / "missing")) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.get("/ready")
        assert r.status_code == 503 and "not loaded" in r.json()["detail"]
        assert client.post("/predict", json={"questions": ["q"]}).status_code == 503


def test_api_serves_predictions_with_headers(fake_artifact: Path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(fake_artifact)) as client:
        ready = client.get("/ready").json()
        assert ready["status"] == "ready" and ready["chunker"] == "window"
        assert ready["artifact_sha256"] == RagService(fake_artifact).artifact_sha256
        model = client.get("/model").json()
        assert model["method"] == "bm25" and model["chunks"] == ready["chunks"]
        r = client.post("/predict", json={"questions": ["What is the capital of Zorvia?"], "k": 3},
                        headers={"x-request-id": "abc123"})
        assert r.status_code == 200
        assert r.headers["x-request-id"] == "abc123"
        assert r.headers["x-model-version"] == ready["model_version"]
        body = r.json()
        assert body["request_id"] == "abc123" and len(body["predictions"]) == 1
        assert len(body["predictions"][0]["passages"]) == 3


def test_api_batch_and_schema_validation(fake_artifact: Path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(fake_artifact)) as client:
        assert len(client.post("/predict", json={"questions": ["a b", "c d", "e f"]}).json()["predictions"]) == 3
        assert client.post("/predict", json={"questions": []}).status_code == 422
        assert client.post("/predict", json={"questions": ["q"] * 9}).status_code == 422
        assert client.post("/predict", json={"questions": ["q"], "k": 0}).status_code == 422
        assert client.post("/predict", json={"questions": ["q"], "k": 21}).status_code == 422
        assert client.post("/predict", json={"questions": ["q"], "temp": 0.7}).status_code == 422
        assert client.post("/predict", json={"questions": ["x" * (MAX_QUESTION_CHARS + 1)]}).status_code == 422


def test_api_response_schema_is_stable(fake_artifact: Path):
    from fastapi.testclient import TestClient

    with TestClient(create_app(fake_artifact)) as client:
        p = client.post("/predict", json={"questions": ["What is the main export of Zorvia?"]}).json()["predictions"][0]
        assert set(p) == {"question", "answer", "abstained", "reason", "citations", "passages",
                          "standout", "threshold", "reader"}
        assert isinstance(p["passages"], list) and set(p["passages"][0]) == {
            "rank", "cid", "article", "text", "start", "end", "score"}


def test_injected_service_is_used_without_loading(fake_artifact: Path):
    from fastapi.testclient import TestClient

    svc = RagService(fake_artifact)
    with TestClient(create_app(fake_artifact / "absent", service=svc)) as client:
        assert client.get("/ready").status_code == 200


def test_types_line_up(service: RagService):
    """A light structural guard: the answer dict has exactly the fields the response model declares."""
    out: dict[str, Any] = service.answer("What is the capital of Zorvia?")
    assert set(out) == {"question", "answer", "abstained", "reason", "citations", "passages",
                        "standout", "threshold", "reader", "model_version"}
