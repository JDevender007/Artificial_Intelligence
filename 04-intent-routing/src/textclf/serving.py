"""Served intent router: a TF-IDF + logistic-regression pipeline plus a confidence threshold.

The published headline is a DistilBERT/TF-IDF blend (0.9341 macro-F1), but the DistilBERT
weights were produced on a Kaggle GPU run and are not committed. What *is* reproducible in this
repository, in seconds and on CPU, is the linear baseline: 0.9130 macro-F1. The service serves
that model and says so everywhere — in `/model`, in `artifacts/metrics.json` and in the model
card. It is not a stand-in for the headline; it is the part of the comparison that can be rebuilt
from the repository alone.

The threshold is the routing decision: above it the intent is auto-routed, below it the message
goes to a human. The threshold is chosen on validation, and the coverage it buys is measured on
the test split exactly once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

MAX_TEXTS = 64
MAX_TEXT_CHARS = 1_000
MIN_CONFIDENCE = 0.0
MAX_CONFIDENCE = 1.0


class ArtifactError(RuntimeError):
    """The artifact is missing, unreadable or lacks the pieces serving needs."""


class InputError(ValueError):
    """A message is empty, too long or not a string."""


@dataclass(frozen=True)
class RouterResult:
    """One routed message."""

    intent: str
    confidence: float
    alternatives: list[dict[str, Any]]
    route: str  # "auto" or "human"

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "alternatives": self.alternatives,
            "route": self.route,
        }


@dataclass(frozen=True)
class IntentRouter:
    """A fitted pipeline, its label list and the routing threshold."""

    pipeline: Any
    labels: list[str]
    threshold: float
    metadata: dict[str, Any]

    @property
    def model_version(self) -> str:
        sha = str(self.metadata.get("git_sha", "unknown"))[:7]
        stamp = str(self.metadata.get("created_utc", "unknown")).replace(":", "").replace("-", "")
        return f"{sha}-{stamp}"

    @classmethod
    def load(cls, path: str | Path) -> IntentRouter:
        """Read a joblib bundle written by ``scripts/export_model.py``.

        Raises:
            ArtifactError: missing file, wrong shape, or a pipeline whose class count does not
                match the stored label list.
        """
        path = Path(path)
        if not path.is_file():
            raise ArtifactError(
                f"no artifact at {path}; run `python scripts/export_model.py` to build it "
                f"(needs data/raw/train.csv and data/raw/test.csv)"
            )
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - one typed error for the API
            raise ArtifactError(f"cannot read {path}: {exc}") from exc
        if not isinstance(bundle, dict) or not {"pipeline", "labels", "threshold"} <= set(bundle):
            raise ArtifactError(f"{path} is not a serving bundle (expected pipeline/labels/threshold)")

        labels = [str(x) for x in bundle["labels"]]
        pipeline = bundle["pipeline"]
        classes = getattr(pipeline, "classes_", None)
        if classes is None or len(classes) != len(labels):
            raise ArtifactError(
                f"{path}: pipeline has {0 if classes is None else len(classes)} classes, "
                f"the bundle lists {len(labels)} labels"
            )
        threshold = float(bundle["threshold"])
        if not MIN_CONFIDENCE < threshold < MAX_CONFIDENCE:
            raise ArtifactError(f"{path}: threshold {threshold} is outside (0, 1)")

        metadata = dict(bundle.get("metadata") or {})
        metadata.setdefault("artifact_sha256", sha256_file(path))
        return cls(pipeline=pipeline, labels=labels, threshold=threshold, metadata=metadata)

    def warnings(self) -> list[str]:
        """Non-fatal mismatches between the build environment and this one."""
        built = self.metadata.get("versions", {})
        out: list[str] = []
        for name, module in (("scikit_learn", "sklearn"), ("numpy", "numpy"), ("pandas", "pandas")):
            recorded = str(built.get(name, ""))
            if not recorded:
                continue
            try:
                current = __import__(module).__version__
            except ImportError:  # pragma: no cover - the import already happened
                continue
            if _major_minor(recorded) != _major_minor(current):
                out.append(f"{name} {recorded} -> {current}: pickle compatibility is not guaranteed")
        return out

    def route(self, texts: list[str], top_k: int = 3,
              threshold: float | None = None) -> list[RouterResult]:
        """Classify and route each message; ``route == "human"`` means below the threshold."""
        if not texts:
            raise InputError("at least one message is required")
        cleaned = [validate_text(t) for t in texts]
        cut = float(self.threshold if threshold is None else threshold)
        if not MIN_CONFIDENCE < cut < MAX_CONFIDENCE:
            raise InputError(f"threshold must be in (0, 1); got {cut}")

        proba = np.asarray(self.pipeline.predict_proba(cleaned), dtype=float)
        column_for_label = {int(c): i for i, c in enumerate(self.pipeline.classes_)}
        order = [column_for_label.get(i, -1) for i in range(len(self.labels))]
        full = np.zeros((len(cleaned), len(self.labels)), dtype=float)
        for label_id, column in enumerate(order):
            if column >= 0:
                full[:, label_id] = proba[:, column]

        k = max(1, min(int(top_k), len(self.labels)))
        results: list[RouterResult] = []
        for row in full:
            ranked = np.argsort(-row)[:k]
            best = int(ranked[0])
            confidence = round(float(row[best]), 6)
            results.append(RouterResult(
                intent=self.labels[best],
                confidence=confidence,
                alternatives=[{"intent": self.labels[int(i)], "probability": round(float(row[i]), 6)}
                              for i in ranked],
                route="auto" if confidence >= cut else "human",
            ))
        return results


def validate_text(text: str) -> str:
    """Whitespace-normalise one message and reject empty or oversized input.

    Raises:
        InputError: not a string, blank, or longer than ``MAX_TEXT_CHARS``.
    """
    if not isinstance(text, str):
        raise InputError(f"message must be a string, got {type(text).__name__}")
    cleaned = " ".join(text.split())
    if not cleaned:
        raise InputError("message is empty")
    if len(cleaned) > MAX_TEXT_CHARS:
        raise InputError(f"message is {len(cleaned)} characters; the limit is {MAX_TEXT_CHARS}")
    return cleaned


def _major_minor(version: str) -> str:
    parts = version.split(".")
    return ".".join(parts[:2])


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
