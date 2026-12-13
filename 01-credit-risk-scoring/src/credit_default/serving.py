"""Artifact loading and scoring for the serving path.

Deliberately free of FastAPI imports: ``api.py`` is a thin HTTP wrapper around these
functions, so the scoring logic can be unit-tested without a server and reused by batch
jobs. The artifact is whatever ``scripts/export_model.py`` wrote -- a single joblib file
holding the fitted pipeline, the decision threshold and a metadata block.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from credit_default.data import BILL_AMT, PAY_AMT, PAY_STATUS

#: Columns the model reads. Demographics are deliberately absent: the pipeline drops them
#: (``drop_protected``) and the API refuses them, so a client cannot make the model depend
#: on a protected attribute even by accident.
REQUIRED_INPUTS: tuple[str, ...] = ("LIMIT_BAL", *PAY_STATUS, *BILL_AMT, *PAY_AMT)

#: Documented bounds, enforced before scoring so a bad row fails loudly instead of
#: producing a confident number from an out-of-range value.
PAY_BOUNDS: tuple[int, int] = (-2, 9)


class ArtifactError(RuntimeError):
    """The artifact is missing, unreadable or does not have the expected shape."""


class InputError(ValueError):
    """A request row is missing a required field or holds an impossible value."""


@dataclass(frozen=True)
class Artifact:
    """A loaded model plus everything needed to explain one prediction.

    ``calibrator`` is a fitted monotone map from raw score to probability (isotonic or a
    one-feature logistic fit), or ``None`` when the pipeline is already probabilistic. It is
    kept as a separate plain scikit-learn object rather than wrapped in
    ``CalibratedClassifierCV`` so the pickle loads across scikit-learn minor versions.
    """

    pipeline: Any
    threshold: float
    metadata: dict[str, Any]
    calibrator: Any | None = None

    @property
    def model_version(self) -> str:
        """Stable identifier for logging and cache busting: ``<git sha>-<created utc>``."""
        sha = str(self.metadata.get("git_sha", "unknown"))[:7]
        created = str(self.metadata.get("created_utc", "unknown")).replace(":", "").replace("-", "")
        return f"{sha}-{created}"


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file, so a log line can name the exact artifact."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_artifact(path: str | Path) -> Artifact:
    """Load a joblib artifact written by ``scripts/export_model.py``.

    Raises:
        ArtifactError: if the file is missing or lacks ``pipeline`` / ``threshold``.
    """
    path = Path(path)
    if not path.is_file():
        raise ArtifactError(
            f"no model artifact at {path}; run `python scripts/export_model.py` to create it"
        )
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - surface as one typed error for the API
        raise ArtifactError(f"cannot read {path}: {exc}") from exc
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "threshold" not in bundle:
        raise ArtifactError(f"{path} is not a serving artifact (expected pipeline + threshold)")
    metadata = dict(bundle.get("metadata") or {})
    metadata.setdefault("artifact_sha256", sha256_file(path))
    return Artifact(
        pipeline=bundle["pipeline"],
        threshold=float(bundle["threshold"]),
        metadata=metadata,
        calibrator=bundle.get("calibrator"),
    )


def records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate request rows and turn them into the frame the pipeline expects.

    Raises:
        InputError: unknown field, missing field, non-integer or out-of-range value.
    """
    if not records:
        raise InputError("at least one record is required")
    allowed = set(REQUIRED_INPUTS)
    for i, record in enumerate(records):
        unknown = set(record) - allowed
        if unknown:
            raise InputError(
                f"record {i} has unknown field(s) {sorted(unknown)}; "
                f"accepted fields are {list(REQUIRED_INPUTS)}"
            )
        missing = allowed - set(record)
        if missing:
            raise InputError(f"record {i} is missing {sorted(missing)}")
    frame = pd.DataFrame(records, columns=list(REQUIRED_INPUTS))
    try:
        numeric = frame.astype("float64")
    except (TypeError, ValueError) as exc:
        raise InputError(f"every field must be an integer: {exc}") from exc
    values = numeric.to_numpy()
    if not np.isfinite(values).all():
        raise InputError("every field must be a finite integer")
    if (values != np.floor(values)).any():
        row, col = np.argwhere(values != np.floor(values))[0]
        raise InputError(
            f"every field must be an integer: record {row} has {REQUIRED_INPUTS[col]}={values[row, col]}"
        )
    frame = numeric.astype("int64")
    if (frame["LIMIT_BAL"] < 1).any():
        raise InputError("LIMIT_BAL must be >= 1 (it is the denominator of utilisation)")
    lo, hi = PAY_BOUNDS
    for col in PAY_STATUS:
        if ((frame[col] < lo) | (frame[col] > hi)).any():
            raise InputError(f"{col} must be between {lo} and {hi}")
    return frame


def predict_probability(artifact: Artifact, frame: pd.DataFrame) -> np.ndarray:
    """P(default next month) for a validated frame, applying the calibrator if present."""
    raw = np.asarray(artifact.pipeline.predict_proba(frame))[:, 1]
    if artifact.calibrator is None:
        return raw
    calibrated = artifact.calibrator.predict(raw)
    return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)


class IsotonicCalibrator:
    """Monotone map fitted on held-out scores; ``predict`` takes a 1-D array of scores.

    Wrapped in this package rather than storing the bare ``IsotonicRegression`` so the
    artifact always exposes the same one-argument ``predict`` as the sigmoid calibrator.
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(raw, dtype=float).ravel()), dtype=float)


class SigmoidCalibrator:
    """Logistic map fitted on held-out scores; ``predict`` takes a 1-D array of scores."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, raw: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw, dtype=float).reshape(-1, 1)
        return np.asarray(self.model.predict_proba(scores))[:, 1]


def score(artifact: Artifact, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score rows: probability of default in the next month, plus the routing decision.

    ``decision`` is ``review`` when the probability reaches the artifact's threshold
    (chosen on a held-out slice, not on test) and ``approve`` otherwise. The threshold is
    returned with every row so a caller can audit a decision without loading the artifact.
    """
    frame = records_to_frame(records)
    probs = predict_probability(artifact, frame)
    return [
        {
            "default_probability": round(float(p), 6),
            "decision": "review" if p >= artifact.threshold else "approve",
            "threshold": round(float(artifact.threshold), 6),
            "model_version": artifact.model_version,
        }
        for p in probs
    ]


def version_warnings(artifact: Artifact) -> list[str]:
    """Warn when the running scikit-learn differs from the one that pickled the artifact.

    Pickles are not guaranteed to load across minor versions; failing loudly at startup is
    better than serving subtly different probabilities.
    """
    import sklearn

    pinned = str((artifact.metadata.get("versions") or {}).get("scikit_learn", ""))
    current = sklearn.__version__
    if not pinned:
        return ["artifact does not record its scikit-learn version"]
    if pinned.split(".")[:2] != current.split(".")[:2]:
        return [
            f"artifact was pickled with scikit-learn {pinned}, running {current}; "
            "rebuild the artifact in this environment (scripts/export_model.py)"
        ]
    return []


def metadata_json(artifact: Artifact) -> str:
    """Artifact metadata as indented JSON (used by ``/model`` and the CLI)."""
    return json.dumps(artifact.metadata, indent=2, sort_keys=True)
