"""Package trained YOLO weights for serving.

Ultralytics checkpoints already carry their own architecture, so there is nothing to
reassemble; the export copies the weights next to an ``export.json`` that records what a log
line and a model card need (SHA-256, git SHA, class names, the run's metrics).

    python scripts/export_model.py \
        --weights outputs/ppe/runs/pretrained_n_s0/weights/best.pt \
        --metrics reports/kaggle_t4/results.json

The metrics file is copied verbatim; this script never computes or edits a number.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppedet.serving import sha256_file  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="best.pt written by Ultralytics")
    ap.add_argument("--metrics", default=None, help="JSON with the run's metrics (copied as-is)")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--default-conf", type=float, default=0.25)
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"{weights} not found; train first (GPU): python scripts/run_experiment.py")

    metrics: dict[str, Any] = {}
    if args.metrics:
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            raise SystemExit(f"{args.metrics} must contain a JSON object")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "model.pt"
    if weights.resolve() != target.resolve():
        shutil.copy2(weights, target)

    metadata: dict[str, Any] = {
        "kind": "ultralytics-weights",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "weights_sha256": sha256_file(target),
        "source_weights": str(weights),
        "default_conf": args.default_conf,
        "metrics": metrics,
        "note": (
            "metrics are copied from the training/eval run; the service does not re-measure "
            "mAP, because that needs the dataset"
        ),
    }
    (out_dir / "export.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"weights   {target}  ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"metadata  {out_dir / 'export.json'}")
    print(f"sha256    {metadata['weights_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
