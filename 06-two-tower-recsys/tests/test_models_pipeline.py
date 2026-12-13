from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from movierec.config import TowerConfig
from movierec.models import BPRRecommender, Popularity, TwoTower, TwoTowerRecommender, known_users
from movierec.utils import read_jsonl


def test_popularity_ranks_by_train_counts(ds):
    s = Popularity(ds).score_fn("test")(np.array([0, 1]))
    assert s.shape == (2, ds.n_items)
    assert np.argmax(s[0]) == np.argmax(ds.item_counts("train"))


def test_bpr_cold_users_fall_back_to_popularity(ds, smoke_cfg):
    rec = BPRRecommender(ds, smoke_cfg.bpr, smoke_cfg.train, torch.device("cpu"))
    cold = np.flatnonzero(~known_users(ds))
    assert len(cold)
    s = rec.score_fn("test")(cold[:3])
    assert np.allclose(s, Popularity(ds).scores)


def test_two_tower_vectors_normalised_and_loss_finite(ds, smoke_cfg):
    torch.manual_seed(0)
    rec = TwoTowerRecommender(ds, smoke_cfg.tower, smoke_cfg.train, torch.device("cpu"))
    loss = next(iter(rec._batches()))
    assert torch.isfinite(loss)
    iv = rec.item_vectors()
    assert iv.shape == (ds.n_items, smoke_cfg.tower.dim)
    assert torch.allclose(iv.norm(dim=-1), torch.ones(ds.n_items), atol=1e-5)


def test_features_change_cold_user_embedding():
    cfg = TowerConfig(dim=8, emb=4, hidden=8)
    m = TwoTower(5, 6, cfg, np.full((6, 6), 18), np.zeros(6, dtype=np.int64)).eval()
    uid, hist = torch.tensor([5, 5]), torch.full((2, 3), -1)
    v = m.user_vec(uid, torch.tensor([[0, 1, 2], [1, 3, 4]]), hist)
    assert not torch.allclose(v[0], v[1])


def test_shared_history_is_a_mean_of_item_tower_vectors(ds, smoke_cfg):
    """One encoder for both sides: the history vector is the mean of the item tower's *unit* vectors."""
    from movierec.config import tower_variant

    torch.manual_seed(0)
    cfg = tower_variant(smoke_cfg.tower, "two_tower_shared")
    assert cfg.shared_hist and cfg.use_features
    rec = TwoTowerRecommender(ds, cfg, smoke_cfg.train, torch.device("cpu"))
    assert not hasattr(rec.model, "hist")  # no separate history id table
    hist = torch.tensor([[3, -1, -1], [3, 4, -1]])
    v = rec.model.history_vec(hist)
    assert v.shape == (2, cfg.dim)
    with torch.no_grad():
        a = rec.model.item_vec(torch.tensor([3]), torch.tensor([3]))[0]
        b = rec.model.item_vec(torch.tensor([4]), torch.tensor([4]))[0]
    assert torch.allclose(v[0], a, atol=1e-6)  # padding is masked out, not averaged in
    assert torch.allclose(v[1], (a + b) / 2, atol=1e-5)
    empty = rec.model.history_vec(torch.full((1, 3), -1, dtype=torch.long))
    assert torch.allclose(empty, torch.zeros(1, cfg.dim))  # no history -> no invented item


def test_prior_counts_only_use_the_visible_splits(ds, smoke_cfg):
    torch.manual_seed(0)
    rec = TwoTowerRecommender(ds, smoke_cfg.tower, smoke_cfg.train, torch.device("cpu"))
    train = np.log1p(ds.item_counts("train"))
    upto_val = np.log1p(ds.item_counts("train", "val"))
    assert np.allclose(rec.log_prior("val").cpu().numpy(), train)
    assert np.allclose(rec.log_prior("test").cpu().numpy(), upto_val)
    users = np.array([0, 1])
    plain = rec.score_fn("test")(users)
    rec.prior_alpha = 1e6  # a dominating prior must collapse the ranking to the popular item
    assert np.array_equal(rec.score_fn("test")(users).argmax(1), np.full(2, int(upto_val.argmax())))
    rec.prior_alpha = 0.0
    assert np.allclose(rec.score_fn("test")(users), plain)  # 0.0 is exactly the plain model


def test_prior_selection_reads_validation_only_and_breaks_ties_at_zero(ds, smoke_cfg):
    from movierec.config import tower_variant
    from movierec.experiment import select_prior

    torch.manual_seed(0)
    cfg = tower_variant(smoke_cfg.tower, "two_tower_pp")
    rec = TwoTowerRecommender(ds, cfg, smoke_cfg.train, torch.device("cpu"))
    cutoffs: list[str] = []
    orig = rec.score_fn
    rec.score_fn = lambda cutoff: (cutoffs.append(cutoff), orig(cutoff))[1]
    info = select_prior(rec, ds.targets("val"), ds.seen_matrix("train"), cfg.pop_prior_grid)
    assert set(cutoffs) == {"val"}  # never scores the test period during selection
    assert info["prior_alpha"] in cfg.pop_prior_grid
    vals = [info["prior_grid_val"][f"{a:g}"] for a in cfg.pop_prior_grid]
    assert info["prior_val_recall@10"] == pytest.approx(max(vals))
    if len(set(vals)) == 1:  # an untrained model ties: the smallest weight must win
        assert info["prior_alpha"] == 0.0 and rec.prior_alpha == 0.0


def test_smoke_experiment_writes_reports_and_resumes(smoke_run, smoke_cfg):
    out = smoke_run
    rows = read_jsonl(out / "results.jsonl")
    assert len(rows) == len(smoke_cfg.models) * len(smoke_cfg.seeds)
    for f in ("results.md", "segments.md", "bootstrap.md", "error_analysis.md", "index.md", "data_summary.md"):
        assert (out / f).exists(), f
    for r in rows:
        assert 0 <= r["recall@10"] <= 1 and 0 <= r["ndcg@10"] <= 1
    pop = [r for r in rows if r["model"] == "popularity"]
    assert pop[0]["recall@10"] == pytest.approx(pop[1]["recall@10"])  # deterministic
    from movierec.experiment import run_experiment

    run_experiment(smoke_cfg)  # every (model, seed) is skipped
    assert len(read_jsonl(out / "results.jsonl")) == len(rows)
    meta = json.loads((out / "serve" / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["item_raw"]) == np.load(out / "serve" / "item_vecs.npy").shape[0]


def test_service_endpoints(smoke_run):
    from fastapi.testclient import TestClient

    from movierec.service import create_app

    # The artifact is loaded by the lifespan, so the client has to be a context manager: /ready is 503
    # until it is, by design (liveness and readiness answer different questions).
    with TestClient(create_app(smoke_run / "serve")) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").status_code == 200
        meta = json.loads((smoke_run / "serve" / "meta.json").read_text(encoding="utf-8"))
        uid = meta["user_raw"][0]
        r = client.get(f"/recommend/{uid}?k=5")
        assert r.status_code == 200 and len(r.json()["items"]) == 5
        seen = {meta["item_raw"][i] for i in meta["seen"].get("0", [])}
        assert not seen & {it["movie_id"] for it in r.json()["items"]}
        assert client.get("/recommend/99999999").status_code == 404
        liked = meta["item_raw"][:3]
        body = {"gender": "F", "age": 25, "occupation": 3, "liked_movie_ids": liked, "k": 4}
        r = client.post("/recommend/cold", json=body)
        assert r.status_code == 200 and len(r.json()["items"]) == 4
        assert not set(liked) & {it["movie_id"] for it in r.json()["items"]}
        assert client.post("/recommend/cold", json={"gender": "F", "age": 26, "occupation": 3}).status_code == 422


def test_service_applies_the_exported_prior(smoke_run):
    """A prior.json written by the experiment reranks the candidates; without it nothing changes."""
    import shutil

    from movierec.service import Recommender

    src, dst = smoke_run / "serve", smoke_run / "serve_pp"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    plain = Recommender(dst)
    assert plain.prior_alpha == 0.0 and plain.log_prior is None
    user = int(meta["user_raw"][0])
    u = plain.user_of[user]
    vec = plain.user_vecs[u]
    pool = plain.index.recommend(vec, 50, plain.seen.get(u, set()))
    target = pool[4][0]  # fifth best on the plain dot product, so only the prior can lift it
    plain_top = int(meta["item_raw"][plain.recommend_indices(user, 3)[0][0]])
    logp = np.zeros(len(meta["item_raw"]), dtype=np.float32)
    logp[target] = 1.0  # alpha 10 x 1.0 dominates a dot product in [-1, 1]
    (dst / "prior.json").write_text(json.dumps({"alpha": 10.0, "log_prior_test": logp.tolist()}), encoding="utf-8")
    rec = Recommender(dst)
    assert rec.prior_alpha == 10.0
    assert int(meta["item_raw"][rec.recommend_indices(user, 3)[0][0]]) == int(meta["item_raw"][target])
    (dst / "prior.json").unlink()
    assert int(meta["item_raw"][Recommender(dst).recommend_indices(user, 3)[0][0]]) == plain_top


def test_service_rejects_a_mismatched_prior(smoke_run):
    import shutil

    from movierec.service import Recommender

    dst = smoke_run / "serve_bad_prior"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(smoke_run / "serve", dst)
    (dst / "prior.json").write_text(json.dumps({"alpha": 1.0, "log_prior_test": [0.0, 1.0]}), encoding="utf-8")
    from movierec.serving import ArtifactError

    with pytest.raises(ArtifactError):
        Recommender(dst)


def test_export_serving_writes_the_prior_only_when_used(ds, smoke_cfg, tmp_path):
    from movierec.config import tower_variant
    from movierec.experiment import export_serving

    torch.manual_seed(0)
    rec = TwoTowerRecommender(ds, smoke_cfg.tower, smoke_cfg.train, torch.device("cpu"))
    export_serving(rec, ds, tmp_path / "plain")
    assert not (tmp_path / "plain" / "prior.json").exists()  # alpha 0.0 -> the plain model, no prior
    rec.cfg = tower_variant(smoke_cfg.tower, "two_tower_pp")
    rec.prior_alpha = 0.05
    export_serving(rec, ds, tmp_path / "pp")
    prior = json.loads((tmp_path / "pp" / "prior.json").read_text(encoding="utf-8"))
    assert prior["alpha"] == 0.05 and len(prior["log_prior_test"]) == ds.n_items
