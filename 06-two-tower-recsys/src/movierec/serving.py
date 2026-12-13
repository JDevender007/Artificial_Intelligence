"""Serving core: load an exported two-tower artifact and turn it into ranked movie ids.

The artifact is the ``serve/`` directory written by ``scripts/export_model.py`` (which calls the
experiment's own ``export_serving``): item vectors, one user vector per MovieLens user, the
checkpoint needed to embed a *new* user from features + liked movies, the seen-item lists, and —
when the served model is ``two_tower_pp`` — the inference popularity prior it was scored with.

Nothing here is retrained or re-tuned at load time. The only arithmetic is a dot product, the
seen-item filter and, if a prior was exported, ``score + alpha * log1p(count)`` over a wider
candidate pool than ``k`` — the exact reranking the experiment scored.

Why there is no confidence threshold here: the scores are inner products between two learned
vectors, not calibrated probabilities. A cut-off on them would be a number with no meaning
(a cold user's dot products are on a different scale from a warm user's), so the API returns the
top-k and says so in the model card instead of inventing a threshold.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import AGES, N_OCC
from .index import ItemIndex, faiss_available
from .models import load_two_tower

MAX_K = 100
RERANK_POOL = 8  # the prior needs a wider pool than k; same multiplier the service always used
MIN_POOL = 50


class ArtifactError(RuntimeError):
    """The serve directory is missing, incomplete, or internally inconsistent."""


class InputError(ValueError):
    """A request the model cannot answer: unknown age code, bad occupation, k out of range."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Recommender:
    """Loads ``serve_dir`` once; the API and ``scripts/export_model.py`` both score through it.

    If the exported model carried an inference popularity prior (``prior.json``), every candidate
    list is reranked with ``score + alpha * log1p(item count)`` over a wider candidate set, which is
    the same arithmetic the experiment scored. Without the file the behaviour is exactly the plain
    dot product.
    """

    def __init__(self, serve_dir: str | Path) -> None:
        d = Path(serve_dir)
        if not d.is_dir():
            raise ArtifactError(f"no exported artifact at {d}; run `python scripts/export_model.py`")
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"{d / 'meta.json'} is missing or unreadable: {exc}") from exc
        missing = [k for k in ("item_raw", "titles", "genres", "user_raw", "seen") if k not in meta]
        if missing:
            raise ArtifactError(f"{d / 'meta.json'} lacks {missing}; rebuild the artifact")

        self.serve_dir = d
        self.item_raw = np.array(meta["item_raw"])
        self.titles, self.genres = meta["titles"], meta["genres"]
        self.user_raw = np.array(meta["user_raw"])
        self.item_of = {int(r): n for n, r in enumerate(self.item_raw)}
        self.user_of = {int(r): n for n, r in enumerate(self.user_raw)}
        self.seen = {int(u): set(v) for u, v in meta["seen"].items()}

        try:
            self.user_vecs = np.load(d / "user_vecs.npy")
            item_vecs = np.load(d / "item_vecs.npy")
        except (OSError, ValueError) as exc:
            raise ArtifactError(f"{d} has unreadable vectors: {exc}") from exc
        if self.user_vecs.shape[0] != len(self.user_raw):
            raise ArtifactError(f"{d / 'user_vecs.npy'} has {self.user_vecs.shape[0]} rows, "
                                f"expected one per user ({len(self.user_raw)})")
        if item_vecs.shape[0] != len(self.item_raw):
            raise ArtifactError(f"{d / 'item_vecs.npy'} has {item_vecs.shape[0]} rows, "
                                f"expected one per item ({len(self.item_raw)})")
        self.index = ItemIndex(item_vecs, "flat" if faiss_available() else "numpy")
        try:
            ckpt = torch.load(d / "two_tower.pt", map_location="cpu", weights_only=True)
            self.model = load_two_tower(ckpt)
        except Exception as exc:  # noqa: BLE001 - one typed error for the API
            raise ArtifactError(f"{d / 'two_tower.pt'} cannot be loaded: {exc}") from exc
        self.history_len = self.model.cfg.history_len

        self.prior_alpha, self.log_prior = 0.0, None
        prior_path = d / "prior.json"
        if prior_path.exists():
            try:
                prior = json.loads(prior_path.read_text(encoding="utf-8"))
                lp = np.asarray(prior["log_prior_test"], dtype=np.float32)
                alpha = float(prior["alpha"])
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ArtifactError(f"{prior_path} is malformed: {exc}") from exc
            if lp.shape[0] != len(self.item_raw):
                raise ArtifactError(f"{prior_path} has {lp.shape[0]} items, the index has {len(self.item_raw)}")
            self.prior_alpha, self.log_prior = alpha, lp

        self.metrics: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        for name, target in (("metrics.json", "metrics"), ("metadata.json", "metadata")):
            p = d / name
            if p.exists():
                try:
                    setattr(self, target, json.loads(p.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    setattr(self, target, {})

    @property
    def checkpoint_sha256(self) -> str:
        cached = self.__dict__.get("_sha")
        if cached is None:
            cached = self.__dict__["_sha"] = _sha256(self.serve_dir / "two_tower.pt")
        return str(cached)

    @property
    def model_version(self) -> str:
        """``<git-sha7>-<created>`` when the exporter wrote metadata, else ``sha-<checkpoint sha7>``."""
        sha = str(self.metadata.get("git_sha", ""))[:7]
        stamp = str(self.metadata.get("created_utc", "")).replace(":", "").replace("-", "")
        if sha and stamp:
            return f"{sha}-{stamp}"
        return f"sha-{self.checkpoint_sha256[:7]}"

    # -- ranking -----------------------------------------------------------------------------------

    def _recommend(self, vec: np.ndarray, k: int, seen: set[int]) -> list[tuple[int, float]]:
        """Top-k item indices with seen items removed, reranked with the popularity prior when exported."""
        if not self.prior_alpha:
            return self.index.recommend(vec, k, seen)
        assert self.log_prior is not None
        n = min(len(self.item_raw), max(k * RERANK_POOL, MIN_POOL))  # reranking needs a wider pool than k
        hits = self.index.recommend(vec, n, seen)
        if not hits:
            return hits
        idx = np.array([i for i, _ in hits])
        score = np.array([s for _, s in hits], dtype=np.float32) + self.prior_alpha * self.log_prior[idx]
        order = np.argsort(-score, kind="stable")[:k]
        return [(int(idx[j]), float(score[j])) for j in order]

    def recommend_indices(self, user_id: int, k: int) -> list[tuple[int, float]]:
        """(item index, score) for a known user, best first. Raises ``KeyError`` if the user is unknown."""
        if not 1 <= k <= MAX_K:
            raise InputError(f"k must be in 1..{MAX_K}; got {k}")
        if int(user_id) not in self.user_of:
            raise KeyError(user_id)
        u = self.user_of[int(user_id)]
        return self._recommend(self.user_vecs[u], int(k), self.seen.get(u, set()))

    def recommend_cold(self, gender: str, age: int, occupation: int, liked_movie_ids: list[int],
                       k: int) -> list[tuple[int, float]]:
        """Embed a new user from features + liked movies and rank the catalogue for them."""
        if not 1 <= k <= MAX_K:
            raise InputError(f"k must be in 1..{MAX_K}; got {k}")
        if gender not in ("F", "M"):
            raise InputError("gender must be 'F' or 'M'")
        if age not in AGES:
            raise InputError(f"age must be one of {AGES}")
        if not 0 <= occupation < N_OCC:
            raise InputError(f"occupation must be in 0..{N_OCC - 1}; got {occupation}")
        liked = [self.item_of[m] for m in liked_movie_ids if m in self.item_of][-self.history_len:]
        with torch.no_grad():
            hist = torch.full((1, self.history_len), -1, dtype=torch.long)
            if liked:
                hist[0, -len(liked):] = torch.tensor(liked)
            feat = torch.tensor([[int(gender == "M"), AGES.index(age), occupation]])
            uid = torch.tensor([self.model.n_users])  # the "unknown user" id the model trained for
            q = self.model.user_vec(uid, feat, hist).numpy()[0]
        return self._recommend(q, int(k), set(liked))
