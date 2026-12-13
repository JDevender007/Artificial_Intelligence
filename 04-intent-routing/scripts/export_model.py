"""Build the served intent router: TF-IDF + logistic regression, threshold chosen on validation.

This is deliberately **not** the published headline. The headline is the DistilBERT / TF-IDF
blend (0.9341 macro-F1), and the DistilBERT weights live in a Kaggle output, not in git. Serving
them would mean serving an artifact nobody can rebuild. The linear baseline trains here in under
a minute and measures itself, so that is what ships.

Pipeline:
  1. load the committed split (configs/banking77.yaml -> data/raw/{train,test}.csv);
  2. grid-search C on the validation macro-F1 (the experiment's own ``fit_tfidf_lr``);
  3. choose the routing threshold on validation, subject to a minimum coverage;
  4. score the test split ONCE and write both the bundle and `artifacts/metrics.json`.

    python scripts/export_model.py --config configs/serve.yaml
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

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from textclf.baselines import fit_tfidf_lr  # noqa: E402
from textclf.config import load_config  # noqa: E402
from textclf.data import load_splits, split_stats  # noqa: E402
from textclf.metrics import classification_metrics, ece  # noqa: E402
from textclf.serving import sha256_file  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _choose_threshold(val_proba: np.ndarray, val_y: np.ndarray, min_coverage: float,
                      grid: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Maximise auto-routed accuracy subject to ``coverage >= min_coverage`` on validation."""
    conf = val_proba.max(axis=1)
    pred = val_proba.argmax(axis=1)
    best: tuple[float, float, float] | None = None  # (threshold, accuracy, coverage)
    start, stop, step = float(grid["start"]), float(grid["stop"]), float(grid["step"])
    for threshold in np.arange(start, stop + step / 2, step):
        auto = conf >= threshold
        coverage = float(auto.mean())
        if coverage < min_coverage:
            continue
        accuracy = float((pred[auto] == val_y[auto]).mean()) if auto.any() else 0.0
        # Prefer accuracy; break ties towards higher coverage (more messages handled for free).
        if best is None or accuracy > best[1] + 1e-12 or (
            abs(accuracy - best[1]) <= 1e-12 and coverage > best[2]
        ):
            best = (float(threshold), accuracy, coverage)
    if best is None:
        raise SystemExit(
            f"no threshold in the grid reaches coverage {min_coverage}; widen threshold_grid"
        )
    # The grid is decimal steps; rounding keeps `threshold` readable in JSON and logs.
    return round(best[0], 2), {"val_auto_accuracy": round(best[1], 6), "val_coverage": round(best[2], 6)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/serve.yaml")
    ap.add_argument("--seed", type=int, default=0, help="LR random_state (lbfgs result does not depend on it)")
    args = ap.parse_args()

    serve_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    exp_path = Path(serve_cfg.get("experiment", "configs/banking77.yaml"))
    min_coverage = float(serve_cfg.get("min_coverage", 0.75))
    grid = dict(serve_cfg.get("threshold_grid", {"start": 0.05, "stop": 0.96, "step": 0.01}))
    out_dir = Path(serve_cfg.get("out", "artifacts"))

    cfg = load_config(exp_path)
    splits = load_splits(cfg.data)
    train_x, train_y = splits.train.text.tolist(), splits.train.label.to_numpy()
    val_x, val_y = splits.val.text.tolist(), splits.val.label.to_numpy()
    test_x, test_y = splits.test.text.tolist(), splits.test.label.to_numpy()

    # The experiment's own fit: C selected on validation macro-F1, model refit on train only.
    fit = fit_tfidf_lr(cfg.tfidf, train_x, train_y, val_x, val_y, len(splits.labels), args.seed)
    pipeline = fit.model.model  # SklearnPredictor -> Pipeline
    print(f"tfidf_lr     C={fit.info['C']}  val macro-F1 {fit.info['val_macro_f1']:.4f}  "
          f"{fit.info['n_features']} features  {fit.info['fit_s']:.1f} s")

    val_proba = pipeline.predict_proba(val_x)
    threshold, val_at = _choose_threshold(val_proba, val_y, min_coverage, grid)
    print(f"threshold    {threshold:.2f}  (chosen on validation: coverage {val_at['val_coverage']:.4f}, "
          f"auto accuracy {val_at['val_auto_accuracy']:.4f})")

    # Test is scored once, here.
    proba = pipeline.predict_proba(test_x)
    pred = proba.argmax(axis=1)
    base = classification_metrics(test_y, pred, len(splits.labels))
    conf = proba.max(axis=1)
    auto = conf >= threshold
    metrics: dict[str, Any] = {
        "model": "tfidf_lr",
        "macro_f1": round(base["macro_f1"], 6),
        "accuracy": round(base["accuracy"], 6),
        "ece": round(ece(proba, test_y), 6),
        "threshold": threshold,
        "coverage": round(float(auto.mean()), 6),
        "auto_accuracy": round(float((pred[auto] == test_y[auto]).mean()), 6),
        "human_share": round(float(1.0 - auto.mean()), 6),
        "test_rows": int(len(test_y)),
        "test_classes": int(len(np.unique(test_y))),
        "params": {"C": fit.info["C"], "n_features": int(fit.info["n_features"])},
        "selection": val_at,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / "model.joblib"
    dataset = Path(cfg.data.raw_dir)
    metadata: dict[str, Any] = {
        "kind": "served-baseline-refit",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "model": "tfidf_lr",
        "threshold": threshold,
        "labels": splits.labels,
        "metrics": metrics,
        "data": {
            "rows": split_stats(splits)["train"]["rows"] + split_stats(splits)["val"]["rows"],
            "train_csv_sha256": sha256_file(dataset / "train.csv"),
            "test_csv_sha256": sha256_file(dataset / "test.csv"),
            "split_seed": cfg.data.split_seed,
            "val_fraction": cfg.data.val_fraction,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "source_config": str(exp_path),
        "note": (
            "the served model is the linear baseline, not the published DistilBERT/TF-IDF blend "
            "(0.9341); the served numbers here were measured on this machine from the committed split"
        ),
    }
    joblib.dump({"pipeline": pipeline, "labels": splits.labels, "threshold": threshold,
                 "metadata": metadata}, artifact)
    (out_dir / "metrics.json").write_text(
        json.dumps({"model_version": f"{metadata['git_sha'][:7]}-{metadata['created_utc']}",
                    **metrics}, indent=2), encoding="utf-8")

    # Load it back the way the service will.
    from textclf.serving import IntentRouter

    reloaded = IntentRouter.load(artifact)
    sample = reloaded.route(test_x[:2])
    if len(sample) != 2 or len(reloaded.labels) != len(splits.labels):
        raise SystemExit("artifact round-trip changed the router")

    print(f"artifact     {artifact}")
    print(f"test         {metrics['test_rows']} rows")
    print(f"  macro_f1   {metrics['macro_f1']:.4f}")
    print(f"  accuracy   {metrics['accuracy']:.4f}")
    print(f"  ece        {metrics['ece']:.4f}")
    print(f"  coverage   {metrics['coverage']:.4f} at threshold {threshold:.2f} "
          f"(auto accuracy {metrics['auto_accuracy']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
