"""Serving path: retrieve evidence for a question, gate on confidence, quote an answer span.

What is served, and why it is this half of the project:

* **Retrieval is the part a clean checkout can rebuild.** The committed report's retrieval table is
  BM25 vs dense vs hybrid; BM25 needs no model weights, so the service ships the sparse retriever over
  the chunker the run chose (``window``, 100-token windows, 25 overlap) over the same 35-article dev
  corpus the report indexed, so its recall is measured on the same 2038 chunks.
* **Generation is not served.** ``rag_ft`` is Qwen2.5-1.5B-Instruct plus a QLoRA adapter trained on a
  T4; neither the base weights nor the adapter are in git, and a CPU image cannot run them. The
  served reader is a deterministic sentence-level extractive baseline, so a response is a *quoted
  sentence* from a cited passage, never generated text. The model card states the EM/F1 gap.
* **Abstention is the one calibrated decision here.** The gate is the ``standout`` statistic: how far
  the best passage's BM25 score sits above the rest of that same query's pool, in standard
  deviations. It is query-relative, so it does not reward long questions the way a raw BM25 score
  does. The threshold is chosen on the validation split and measured once on test; it is a heuristic
  gate, not a probability, and the response says so.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ragqa.bm25 import BM25
from ragqa.chunking import Chunk
from ragqa.text import tokenize

MAX_QUESTION_CHARS = 500
MAX_K = 20
MIN_K = 1
POOL = 20  # the pool the standout statistic is measured against

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP = frozenset(
    """a an the of in on at to for from by with and or but if then than that this these those is are was were be
    been being do does did what which who whom whose when where why how many much""".split())


class ArtifactError(RuntimeError):
    """The artifact is missing, incomplete or internally inconsistent."""


class InputError(ValueError):
    """The question or k cannot be served."""


@dataclass(frozen=True)
class Passage:
    """One retrieved chunk, as the API returns it."""

    rank: int  # 1-based, the number the answer cites
    cid: int
    article: str
    text: str
    start: int
    end: int
    score: float


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def standout(scores: np.ndarray, pool: int = POOL) -> float:
    """(best - mean of the best ``pool``) / sd of that pool: a query-relative strength, in sigmas.

    Returns 0.0 when nothing matches (all scores zero) instead of dividing by zero.
    """
    s = np.asarray(scores, dtype=float)
    if s.size == 0 or not np.isfinite(s).all():
        return 0.0
    top = np.sort(s)[::-1][: min(pool, s.size)]
    spread = float(top[1:].std()) if top.size > 1 else 0.0
    if spread <= 0.0:
        return 0.0
    return float((top[0] - top[1:].mean()) / spread)


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOP and len(t) > 1}


def sentences(text: str) -> list[str]:
    """Split a chunk into sentences (and paragraph breaks); no sentence is empty or whitespace-only."""
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


class ExtractiveReader:
    """Deterministic sentence-level baseline: quote the sentence that overlaps the question most.

    Not a trained reader. The report's ``rag_ft`` generator is Qwen2.5-1.5B plus a QLoRA adapter, and
    neither is in git, so this baseline is what the service can run on CPU: pick the passage with the
    most question terms, then its sentence with the most question terms. Ties go to the earlier
    passage/sentence so the output is stable. ``read`` returns ``None`` when no sentence shares a
    content term with the question, which the service treats as "no answer-shaped span".
    """

    def __init__(self, max_tokens: int = 40) -> None:
        self.max_tokens = max_tokens

    def read(self, question: str, passages: list[Passage]) -> tuple[int, str] | None:
        """(0-based index into ``passages``, quoted sentence) or None."""
        q = _content_tokens(question)
        if not q or not passages:
            return None
        best_i, best_sentence, best_hits = -1, "", 0
        for i, p in enumerate(passages):
            for s in sentences(p.text):
                hits = len(q & _content_tokens(s))
                if hits > best_hits:
                    best_i, best_sentence, best_hits = i, s, hits
        if best_i < 0:
            return None
        words = best_sentence.split()
        if len(words) > self.max_tokens:
            best_sentence = " ".join(words[: self.max_tokens])
        return best_i, best_sentence


class RagService:
    """Loads an artifact directory written by ``scripts/export_model.py`` and answers questions."""

    def __init__(self, artifact_dir: str | Path) -> None:
        d = Path(artifact_dir)
        if not d.is_dir():
            raise ArtifactError(f"no artifact at {d}; run `python scripts/export_model.py`")
        try:
            raw = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"{d} is missing chunks.json/config.json: {exc}") from exc
        if not isinstance(raw, list) or not raw:
            raise ArtifactError(f"{d / 'chunks.json'} is empty")
        try:
            self.chunks = [Chunk(int(c["cid"]), str(c["article"]), int(c["start"]), int(c["end"]), str(c["text"]))
                           for c in raw]
            self.k_context = int(cfg["k_context"])
            self.chunker = str(cfg["chunker"])
            self.method = str(cfg.get("method", "bm25"))
            self.threshold = float(cfg["standout_threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactError(f"{d} has an incomplete chunks/config file: {exc}") from exc
        if self.method != "bm25":
            raise ArtifactError(f"artifact says method={self.method!r}; this service only serves bm25")
        if not MIN_K <= self.k_context <= MAX_K:
            raise ArtifactError(f"k_context={self.k_context} is outside {MIN_K}..{MAX_K}")
        self.artifact_dir = d
        self.bm25 = BM25().fit([c.index_text for c in self.chunks])
        self.reader = ExtractiveReader()
        self.metrics: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        for name, attr in (("metrics.json", "metrics"), ("metadata.json", "metadata")):
            p = d / name
            if p.exists():
                try:
                    setattr(self, attr, json.loads(p.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    setattr(self, attr, {})

    # -- identity ----------------------------------------------------------------------------------

    @property
    def artifact_sha256(self) -> str:
        cached = self.__dict__.get("_sha")
        if cached is None:
            cached = self.__dict__["_sha"] = _sha256(self.artifact_dir / "chunks.json")
        return str(cached)

    @property
    def model_version(self) -> str:
        sha = str(self.metadata.get("git_sha", ""))[:7]
        stamp = str(self.metadata.get("created_utc", "")).replace(":", "").replace("-", "")
        if sha and stamp:
            return f"{sha}-{stamp}"
        return f"sha-{self.artifact_sha256[:7]}"

    # -- retrieval ---------------------------------------------------------------------------------

    @staticmethod
    def validate_question(question: str) -> str:
        q = " ".join(str(question).split())
        if not q:
            raise InputError("question is empty")
        if len(q) > MAX_QUESTION_CHARS:
            raise InputError(f"question is {len(q)} characters; the limit is {MAX_QUESTION_CHARS}")
        if not tokenize(q):
            raise InputError("question has no word characters to search with")
        return q

    def _top(self, question: str, k: int | None) -> list[tuple[Chunk, float]]:
        q = self.validate_question(question)
        k = self.k_context if k is None else int(k)
        if not MIN_K <= k <= MAX_K:
            raise InputError(f"k must be in {MIN_K}..{MAX_K}; got {k}")
        k = min(k, len(self.chunks))
        scores = self.bm25.scores(q)
        top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def retrieve(self, question: str, k: int | None = None) -> list[Passage]:
        """The top-k passages for a question, best first, with the rank the answer cites."""
        return [Passage(rank=r, cid=c.cid, article=c.article, text=c.text, start=c.start, end=c.end,
                        score=round(s, 4))
                for r, (c, s) in enumerate(self._top(question, k), start=1)]

    def strength(self, question: str) -> float:
        """The standout statistic for a question, against the whole corpus."""
        return standout(self.bm25.scores(self.validate_question(question)))

    # -- answer ------------------------------------------------------------------------------------

    def answer(self, question: str, k: int | None = None) -> dict[str, Any]:
        """Retrieve, gate on the standout statistic, then quote a sentence from a cited passage.

        Returns a dict the API can serialise directly. ``answer`` is ``None`` whenever the service
        abstains, and ``reason`` says which of the two gates fired.
        """
        q = self.validate_question(question)
        top = self._top(q, k)
        passages = [Passage(rank=r, cid=c.cid, article=c.article, text=c.text, start=c.start, end=c.end,
                            score=round(s, 4)) for r, (c, s) in enumerate(top, start=1)]
        z = self.strength(q)
        base: dict[str, Any] = {
            "question": q,
            "answer": None,
            "abstained": True,
            "reason": "",
            "citations": [],
            "passages": [p.__dict__ for p in passages],
            "standout": round(z, 4),
            "threshold": self.threshold,
            "reader": "sentence-level extractive quote (deterministic baseline; not the fine-tuned model)",
            "model_version": self.model_version,
        }
        if z < self.threshold:
            base["reason"] = (f"no passage stands out for this question (standout {z:.2f} < "
                              f"threshold {self.threshold:.2f})")
            return base

        quoted = self.reader.read(q, passages)
        if quoted is None:
            base["reason"] = "the retrieved passages share no content words with the question"
            return base
        i, sentence = quoted
        base.update({
            "answer": sentence,
            "abstained": False,
            "reason": "quoted from the cited passage",
            "citations": [{"rank": passages[i].rank, "article": passages[i].article,
                           "cid": passages[i].cid}],
        })
        return base
