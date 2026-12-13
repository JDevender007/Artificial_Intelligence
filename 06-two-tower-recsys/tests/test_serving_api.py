"""Tests for the serving path: artifact validation, seen-item filtering, the prior and the HTTP contract.

The artifact here is a deliberately untrained two-tower plus random embeddings. That is enough to
check the mechanics the API depends on (index lookup, filter, rerank, cold-user embedding, shape and
status codes) without training or a MovieLens download; ranking quality is measured by
``scripts/export_model.py``, not by these tests.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from movierec import service
from movierec.config import TowerConfig
from movierec.models import TwoTower
from movierec.service import create_app
from movierec.serving import ArtifactError, InputError, Recommender
from movierec.utils import set_seed

DIM = 8
TOWER = TowerConfig(dim=DIM, emb=4, hidden=8, history_len=5)
GIT_SHA = "abcdef1234567890"


def write_artifact(d: Path, ds: Any, with_prior: bool = True, prior: list[float] | None = None) -> Path:
    """A serve/ directory with random vectors and an untrained tower, in the exporter's layout."""
    set_seed(0)
    d.mkdir(parents=True, exist_ok=True)
    model = TwoTower(ds.n_users, ds.n_items, TOWER, ds.item_genres, ds.item_year)
    ckpt = {"state": model.state_dict(), "n_users": ds.n_users, "n_items": ds.n_items, "tower": asdict(TOWER)}
    torch.save(ckpt, d / "two_tower.pt")
    rng = np.random.default_rng(0)
    np.save(d / "item_vecs.npy", rng.normal(size=(ds.n_items, DIM)).astype(np.float32))
    np.save(d / "user_vecs.npy", rng.normal(size=(ds.n_users, DIM)).astype(np.float32))
    seen = {int(u): g["i"].astype(int).tolist() for u, g in ds.part("train", "val").groupby("u")}
    meta = {"item_raw": ds.item_raw.tolist(), "titles": ds.titles, "genres": ds.genres,
            "user_raw": ds.user_raw.tolist(), "seen": seen}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if with_prior:
        lp = prior if prior is not None else [float(v) for v in rng.normal(size=ds.n_items)]
        (d / "prior.json").write_text(json.dumps({"alpha": 0.5, "log_prior_test": lp}), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps({"serving": {"recall@10": 0.1}}), encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps({"git_sha": GIT_SHA, "created_utc": "2026-01-02T03:04:05Z"}),
                                    encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def artifact(ds: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_artifact(tmp_path_factory.mktemp("serve"), ds)


@pytest.fixture(scope="module")
def rec(artifact: Path) -> Recommender:
    return Recommender(artifact)


def a_user_with_history(ds: Any) -> int:
    users = [int(u) for u, n in ds.part("train", "val").groupby("u").size().items() if n >= 20]
    return users[0]


def test_known_user_gets_k_sorted_items(rec: Recommender, ds: Any) -> None:
    uid = int(ds.user_raw[a_user_with_history(ds)])
    hits = rec.recommend_indices(uid, 5)
    assert len(hits) == 5
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    assert all(0 <= i < len(rec.item_raw) for i, _ in hits)


def test_seen_items_never_come_back(rec: Recommender, ds: Any) -> None:
    u = a_user_with_history(ds)
    seen = rec.seen[u]
    assert seen, "the fixture picked a user with no history"
    returned = {i for i, _ in rec.recommend_indices(int(ds.user_raw[u]), 50)}
    assert not returned & seen


def test_prior_reranks_and_its_weight_is_in_the_score(artifact: Path, ds: Any) -> None:
    u = a_user_with_history(ds)
    uid = int(ds.user_raw[u])
    with_prior = Recommender(artifact)
    plain = Recommender(write_artifact(Path(str(artifact) + "_plain"), ds, with_prior=False))
    a = with_prior.recommend_indices(uid, 10)
    b = plain.recommend_indices(uid, 10)
    assert [i for i, _ in a] != [i for i, _ in b], "alpha=0.5 barely moved a random vector"

    base = plain.user_vecs[u] @ plain.index.vecs.T
    for i, score in a:
        assert score == pytest.approx(float(base[i]) + with_prior.prior_alpha * with_prior.log_prior[i], abs=1e-4)


def test_unknown_user_is_a_key_error(rec: Recommender) -> None:
    with pytest.raises(KeyError):
        rec.recommend_indices(999_999, 5)


@pytest.mark.parametrize("k", [0, 101])
def test_k_bounds(rec: Recommender, ds: Any, k: int) -> None:
    with pytest.raises(InputError, match="k must be"):
        rec.recommend_indices(int(ds.user_raw[0]), k)


def test_cold_user_ranks_and_excludes_liked(rec: Recommender, ds: Any) -> None:
    liked = [int(m) for m in ds.item_raw[:3]]
    hits = rec.recommend_cold("F", 25, 3, liked, 10)
    unlike = rec.recommend_cold("M", 25, 3, [], 10)
    assert len(hits) == 10 and len(unlike) == 10
    liked_idx = {rec.item_of[m] for m in liked}
    assert not ({i for i, _ in hits} & liked_idx)


@pytest.mark.parametrize("kwargs,message", [
    ({"gender": "M", "age": 7}, "age must be"),
    ({"gender": "M", "age": 25, "occupation": 99}, "occupation must be"),
    ({"gender": "X", "age": 25}, "gender must be"),
])
def test_cold_user_input_errors(rec: Recommender, kwargs: dict[str, Any], message: str) -> None:
    full = {"gender": "M", "age": 25, "occupation": 1, "liked_movie_ids": [], "k": 5} | kwargs
    with pytest.raises(InputError, match=message):
        rec.recommend_cold(full["gender"], full["age"], full["occupation"], full["liked_movie_ids"], full["k"])


def test_missing_directory_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="export_model.py"):
        Recommender(tmp_path / "nope")


def test_meta_without_required_keys_is_rejected(artifact: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "meta.json").write_text(json.dumps({"titles": []}), encoding="utf-8")
    with pytest.raises(ArtifactError, match="lacks"):
        Recommender(bad)


def test_prior_that_does_not_match_the_catalogue_is_rejected(ds: Any, tmp_path: Path) -> None:
    d = write_artifact(tmp_path / "bad", ds, prior=[0.1, 0.2])
    with pytest.raises(ArtifactError, match="prior.json"):
        Recommender(d)


def test_health_is_up_before_the_model_is(ds: Any) -> None:
    with TestClient(create_app(serve_dir="missing/dir")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/recommend/1").status_code == 503
        assert client.post("/recommend/cold", json={"gender": "M", "age": 25, "occupation": 1}).status_code == 503


def test_recommend_contract(artifact: Path, ds: Any) -> None:
    uid = int(ds.user_raw[a_user_with_history(ds)])
    assert service.create_app is create_app  # the documented entry point is this factory
    with TestClient(create_app(recommender=Recommender(artifact))) as client:
        r = client.get(f"/recommend/{uid}?k=7", headers={"x-request-id": "req-6"})
        assert r.status_code == 200
        assert r.headers["x-request-id"] == "req-6"
        assert r.headers["x-model-version"].startswith("abcdef1-")
        body = r.json()
        assert body["user"] == str(uid) and body["index"] in ("numpy", "flat")
        assert len(body["items"]) == 7
        assert set(body["items"][0]) == {"movie_id", "title", "genres", "score"}


def test_cold_contract(artifact: Path) -> None:
    with TestClient(create_app(recommender=Recommender(artifact))) as client:
        body = client.post("/recommend/cold", json={"gender": "F", "age": 35, "occupation": 2,
                                                    "liked_movie_ids": [1, 2], "k": 4}).json()
        assert body["user"] == "cold" and len(body["items"]) == 4


def test_bad_payloads(artifact: Path) -> None:
    with TestClient(create_app(recommender=Recommender(artifact))) as client:
        assert client.get("/recommend/999999").status_code == 404
        assert client.get("/recommend/1?k=0").status_code == 422
        assert client.get("/recommend/1?k=101").status_code == 422
        assert client.post("/recommend/cold", json={"gender": "M", "age": 7, "occupation": 1}).status_code == 422
        assert client.post("/recommend/cold", json={"gender": "M", "age": 25, "occupation": 1,
                                                    "extra": 1}).status_code == 422


def test_model_endpoint_describes_the_artifact(artifact: Path) -> None:
    with TestClient(create_app(recommender=Recommender(artifact))) as client:
        body = client.get("/model").json()
        assert body["model_version"].startswith("abcdef1-")
        assert body["prior_alpha"] == 0.5
        assert body["metrics"] == {"serving": {"recall@10": 0.1}}
        assert body["git_sha"] == GIT_SHA
        assert body["checkpoint_sha256"] == Recommender(artifact).checkpoint_sha256
        ready = client.get("/ready").json()
        assert ready["status"] == "ready" and ready["items"] == body["items"]
