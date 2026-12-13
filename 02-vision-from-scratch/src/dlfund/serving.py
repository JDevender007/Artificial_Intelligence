"""Checkpoint loading and image scoring for the serving path.

No FastAPI here: ``api.py`` wraps these functions, and the CLI can use them too. The
checkpoint is a ``state_dict`` from ``dlfund.train`` repackaged by ``scripts/export_model.py``
together with the config needed to rebuild the architecture -- a bare ``best.pt`` cannot be
loaded without knowing which model and input size produced it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn

from dlfund.data import NATIVE, build_transforms
from dlfund.models import build_model

MAX_IMAGE_BYTES = 2_000_000
MAX_BATCH = 8


class ArtifactError(RuntimeError):
    """The checkpoint is missing or does not carry the config needed to rebuild the model."""


class InputError(ValueError):
    """An uploaded image is not decodable or is too large."""


@dataclass(frozen=True)
class ImageClassifier:
    """A rebuilt model plus the exact preprocessing it was trained with."""

    model: nn.Module
    transform: Any
    classes: list[str]
    img_size: int
    in_channels: int
    dataset: str
    model_name: str
    metadata: dict[str, Any]

    @property
    def model_version(self) -> str:
        """``<git sha>-<trained utc>``: identifies the weights behind a prediction."""
        sha = str(self.metadata.get("git_sha", "unknown"))[:7]
        stamp = str(self.metadata.get("created_utc", "unknown")).replace(":", "").replace("-", "")
        return f"{sha}-{stamp}"

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> ImageClassifier:
        """Rebuild the architecture from the bundle and load its weights.

        Raises:
            ArtifactError: file missing, or the bundle lacks ``state_dict``/``config``.
        """
        path = Path(path)
        if not path.is_file():
            raise ArtifactError(
                f"no model artifact at {path}; run `python scripts/export_model.py "
                f"--checkpoint <run>/checkpoints/<run>/best.pt` to create it"
            )
        try:
            bundle = torch.load(path, map_location=device, weights_only=False)
        except Exception as exc:  # noqa: BLE001 - one typed error for the API
            raise ArtifactError(f"cannot read {path}: {exc}") from exc
        if not isinstance(bundle, dict) or "state_dict" not in bundle or "config" not in bundle:
            raise ArtifactError(f"{path} is not a serving bundle (expected state_dict + config)")

        cfg = dict(bundle["config"])
        try:
            model_name = str(cfg["model_name"])
            dataset = str(cfg["dataset"])
            in_channels, native = NATIVE[dataset]
            img_size = int(cfg.get("img_size", native))
            classes = list(cfg["classes"])
            resnet_img_size = int(cfg.get("resnet_img_size", 128))
        except (KeyError, TypeError, ValueError) as exc:
            raise ArtifactError(f"{path} has an incomplete config: {exc}") from exc

        model = build_model(model_name, in_channels, img_size, len(classes), pretrained=False)
        try:
            model.load_state_dict(bundle["state_dict"])
        except (RuntimeError, KeyError) as exc:
            raise ArtifactError(
                f"weights do not match {model_name}/{dataset} ({in_channels}x{img_size}): {exc}"
            ) from exc
        model.eval()

        metadata = dict(bundle.get("metadata") or {})
        metadata.setdefault("artifact_sha256", sha256_file(path))
        return cls(
            model=model,
            transform=build_transforms(dataset, model_name, augment=False, train=False,
                                       resnet_img_size=resnet_img_size),
            classes=classes,
            img_size=img_size,
            in_channels=in_channels,
            dataset=dataset,
            model_name=model_name,
            metadata=metadata,
        )

    def predict(self, images: list[Image.Image], top_k: int = 3) -> list[list[dict[str, Any]]]:
        """Top-k ``{label, probability}`` for each PIL image, batch-scored in one forward pass."""
        if not images:
            raise InputError("at least one image is required")
        tensors = [self._to_tensor(img) for img in images]
        batch = torch.stack(tensors)
        with torch.inference_mode():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1)
        k = max(1, min(int(top_k), len(self.classes)))
        out: list[list[dict[str, Any]]] = []
        for row in probs:
            values, indices = torch.topk(row, k)
            out.append([
                {"label": self.classes[int(i)], "probability": round(float(v), 6)}
                for v, i in zip(values, indices, strict=True)
            ])
        return out

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        mode = "L" if self.in_channels == 1 else "RGB"
        prepared = image.convert(mode).resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        return self.transform(prepared)


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of the artifact, so a log line can name the exact weights."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image(payload: str, max_bytes: int = MAX_IMAGE_BYTES) -> Image.Image:
    """Decode one base64 image (PNG/JPEG/...) into an RGB/L PIL image.

    Raises:
        InputError: not base64, larger than ``max_bytes``, or not an image.
    """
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
    return image
