"""Package a trained checkpoint into a serving bundle.

``dlfund.train`` saves a bare ``state_dict`` (``best.pt``) because that is all a resume needs.
Serving also needs the architecture and input size, so this script writes one file that holds
weights *and* config *and* the provenance a log line should carry.

Training happens on a GPU (see ``configs/cifar10.yaml``); this script never trains.

    python scripts/export_model.py \
        --checkpoint outputs/cifar10/checkpoints/cnn_s0/best.pt \
        --model cnn --dataset cifar10 --metrics outputs/cifar10/seed0_cnn.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dlfund.data import CLASSES, NATIVE  # noqa: E402
from dlfund.models import build_model  # noqa: E402
from dlfund.serving import sha256_file  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_metrics(path: str | None) -> dict[str, Any]:
    """Read a run's metrics JSON if given, refusing anything that is not a mapping."""
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must contain a JSON object")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="best.pt produced by dlfund.train")
    ap.add_argument("--model", required=True, choices=sorted({"linear", "mlp", "cnn", "resnet18"}))
    ap.add_argument("--dataset", required=True, choices=sorted(CLASSES))
    ap.add_argument("--img-size", type=int, default=None, help="defaults to the dataset's native size")
    ap.add_argument("--resnet-img-size", type=int, default=224,
                    help="must match the training config for resnet18")
    ap.add_argument("--metrics", default=None, help="run metrics JSON to copy into the artifact")
    ap.add_argument("--seed", type=int, default=None, help="seed, recorded for provenance")
    ap.add_argument("--out", default="artifacts/model.pt")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        raise SystemExit(
            f"{ckpt} not found. Train first (GPU):\n"
            f"  python scripts/run_experiment.py --config configs/{args.dataset}.yaml"
        )

    in_channels, native = NATIVE[args.dataset]
    img_size = int(args.img_size or native)
    classes = list(CLASSES[args.dataset])

    model = build_model(args.model, in_channels, img_size, len(classes), pretrained=False)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # raises if the checkpoint is for a different architecture
    model.eval()

    metadata: dict[str, Any] = {
        "kind": "served-checkpoint",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "checkpoint": {"path": str(ckpt), "sha256": sha256_file(ckpt)},
        "seed": args.seed,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "metrics": _load_metrics(args.metrics),
        "source_config": f"configs/{args.dataset}.yaml",
        "note": (
            "metrics are copied from the training run that produced this checkpoint; they are "
            "not re-measured here, because re-running the test set needs the dataset"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "model_name": args.model,
                "dataset": args.dataset,
                "img_size": img_size,
                "in_channels": in_channels,
                "classes": classes,
                "resnet_img_size": args.resnet_img_size,
            },
            "metadata": metadata,
        },
        out,
    )

    # Load it back the way the service will: a bundle that cannot be rebuilt is not shippable.
    from dlfund.serving import ImageClassifier

    reloaded = ImageClassifier.load(out)
    if reloaded.classes != classes or reloaded.img_size != img_size:
        raise SystemExit("artifact round-trip changed the config")

    print(f"artifact  {out}")
    print(f"model     {args.model} on {args.dataset} at {in_channels}x{img_size}x{img_size}")
    print(f"classes   {', '.join(classes)}")
    if metadata["metrics"]:
        for key in ("test_acc", "test_macro_f1"):
            if key in metadata["metrics"]:
                print(f"{key:14s} {float(metadata['metrics'][key]):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
