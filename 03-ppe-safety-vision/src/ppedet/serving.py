"""Detection + compliance for the serving path, with the detector injected.

Ultralytics is imported lazily inside :meth:`PPEDetector.load`, so the compliance logic and the
HTTP contract are testable without torch. A test passes any callable that returns boxes; the
service passes the real YOLO model. That boundary is the point: the rule that decides
"violation" is pure numpy and can be argued about on its own.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from ppedet.compliance import assess

DISCLAIMER = (
    "Research demo. Detections can be wrong, and an 'unknown' person means the model could not "
    "tell. Do not use this to discipline workers; a human must review every alert."
)

MAX_IMAGE_BYTES = 6_000_000
MAX_IMAGE_SIDE = 4096


class ArtifactError(RuntimeError):
    """Weights are missing or unreadable."""


class InputError(ValueError):
    """The uploaded image cannot be decoded or is too large."""


@dataclass(frozen=True)
class Detection:
    """What a detector returns for one image: boxes, class ids, scores, class-name map."""

    boxes: np.ndarray
    cls: np.ndarray
    scores: np.ndarray
    names: dict[int, str]


PredictFn = Callable[[np.ndarray, float], Detection]


@dataclass(frozen=True)
class PPEDetector:
    """A detector plus the rule-based compliance layer on top of it."""

    predict_fn: PredictFn
    names: dict[int, str]
    metadata: dict[str, Any]
    default_conf: float = 0.25

    @property
    def model_version(self) -> str:
        sha = str(self.metadata.get("git_sha", "unknown"))[:7]
        stamp = str(self.metadata.get("created_utc", "unknown")).replace(":", "").replace("-", "")
        return f"{sha}-{stamp}"

    @classmethod
    def load(cls, weights: str | Path, default_conf: float = 0.25) -> PPEDetector:
        """Wrap an Ultralytics checkpoint. Raises :class:`ArtifactError` if it is missing."""
        weights = Path(weights)
        if not weights.is_file():
            raise ArtifactError(
                f"no weights at {weights}; train with `python scripts/run_experiment.py "
                f"--config configs/ppe.yaml` or pass --weights"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - the CI image has no torch
            raise ArtifactError(f"ultralytics is not installed: {exc}") from exc

        model = YOLO(str(weights))
        names = {int(k): str(v) for k, v in model.names.items()}

        def predict(image_rgb: np.ndarray, conf: float) -> Detection:
            # Ultralytics reads numpy as BGR (OpenCV convention); the API works in RGB.
            result = model.predict(np.ascontiguousarray(image_rgb[..., ::-1]), conf=conf,
                                   verbose=False)[0]
            return Detection(
                boxes=result.boxes.xyxy.cpu().numpy(),
                cls=result.boxes.cls.cpu().numpy().astype(int),
                scores=result.boxes.conf.cpu().numpy(),
                names=names,
            )

        # Our export writes export.json next to the weights; an Ultralytics run directory keeps
        # it one level up (runs/<run>/weights/best.pt -> runs/<run>/export.json). Prefer ours.
        metadata: dict[str, Any] = {}
        for candidate in (weights.parent / "export.json", weights.parent.parent / "export.json"):
            if candidate.is_file():
                import json

                metadata = json.loads(candidate.read_text(encoding="utf-8"))
                break
        metadata.setdefault("weights_sha256", sha256_file(weights))
        metadata.setdefault("weights_path", str(weights))
        return cls(predict_fn=predict, names=names, metadata=metadata, default_conf=default_conf)

    def analyse(self, image_rgb: np.ndarray, conf: float | None = None) -> dict[str, Any]:
        """Detections plus a per-person compliance row for one RGB image."""
        threshold = float(self.default_conf if conf is None else conf)
        if not 0.0 < threshold < 1.0:
            raise InputError("conf must be in (0, 1)")
        detection = self.predict_fn(image_rgb, threshold)
        boxes = np.asarray(detection.boxes, dtype=float).reshape(-1, 4)
        cls = np.asarray(detection.cls).reshape(-1)
        scores = np.asarray(detection.scores, dtype=float).reshape(-1)
        if not (len(boxes) == len(cls) == len(scores)):
            raise InputError("detector returned mismatched boxes/classes/scores")

        rows: list[dict[str, Any]] = [
            {
                "box": [round(float(v), 2) for v in box],
                "label": str(detection.names.get(int(c), str(c))),
                "score": round(float(s), 4),
            }
            for box, c, s in zip(boxes, cls, scores, strict=True)
        ]
        people = [
            {"person_index": p.person_index, "items": p.items, "overall": p.overall}
            for p in assess(boxes, cls, detection.names)
        ]
        counts: dict[str, int] = {}
        for row in rows:
            label = str(row["label"])
            counts[label] = counts.get(label, 0) + 1
        return {
            "width": int(image_rgb.shape[1]),
            "height": int(image_rgb.shape[0]),
            "conf": threshold,
            "detections": rows,
            "counts": counts,
            "people": people,
            "disclaimer": DISCLAIMER,
        }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image(payload: str, max_bytes: int = MAX_IMAGE_BYTES) -> np.ndarray:
    """Decode a base64 image into an RGB ``uint8`` array, rejecting oversized input."""
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputError(f"image is not valid base64: {exc}") from exc
    if len(raw) > max_bytes:
        raise InputError(f"image is {len(raw)} bytes; the limit is {max_bytes}")
    if not raw:
        raise InputError("image is empty")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InputError(f"payload is not a decodable image: {exc}") from exc
    if max(image.size) > MAX_IMAGE_SIDE:
        raise InputError(f"image is {image.size}; the longest side must be <= {MAX_IMAGE_SIDE}px")
    return np.asarray(image.convert("RGB"), dtype=np.uint8)
