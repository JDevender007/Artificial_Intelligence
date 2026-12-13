"""Export the serving artifact: fit, calibrate, pick a threshold, score test once.

This is **not** the headline model. The published result comes from a tuned + calibrated
pipeline whose Optuna study lives in a gitignored SQLite database, so the tuned
hyper-parameters cannot be exported from the repository. What this script produces is a
refit of the same pipeline at fixed hyper-parameters, and it measures itself honestly:

* train is split into ``fit`` / ``calibration`` slices (stratified, fixed seed);
* the classifier is fit on ``fit``, isotonic calibration and the decision threshold are fit
  on ``calibration`` -- the test split is never used for either;
* the unchanged test split is scored once and the metrics land in
  ``artifacts/metrics.json`` next to the artifact.

Run::

    python scripts/export_model.py                     # uses configs/serve.yaml
    python scripts/export_model.py --config configs/serve.yaml --out artifacts/model.joblib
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
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_default.data import clean, ensure_data, get_xy, load_raw, sha256, split  # noqa: E402
from credit_default.evaluate import best_f1_threshold, compute_metrics  # noqa: E402
from credit_default.models import build_pipeline  # noqa: E402
from credit_default.serving import (  # noqa: E402
    REQUIRED_INPUTS,
    Artifact,
    IsotonicCalibrator,
    SigmoidCalibrator,
    load_artifact,
    predict_probability,
)


def _git_sha() -> str:
    """Short HEAD sha, or 'unknown' when exported from a source tarball."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _versions() -> dict[str, str]:
    import lightgbm
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "pandas": pandas.__version__,
        "numpy": np.__version__,
    }


def build(cfg: dict[str, Any]) -> tuple[Any, Any | None, float, dict[str, Any]]:
    """Fit the pipeline, calibrate it, choose a threshold and measure the test split.

    Calibration and the threshold come from out-of-fold predictions on the training rows, so
    the final model is refit on *all* of train rather than on a reduced slice, and the test
    split is touched exactly once.
    """
    data_cfg = cfg.get("data", {})
    xls = ensure_data(data_cfg.get("raw_dir", "data/raw"))
    df = clean(load_raw(xls))
    train, test = split(df, data_cfg.get("test_size", 0.2), data_cfg.get("split_seed", 42))

    x_train, y_train = get_xy(train)
    x_test, y_test = get_xy(test)

    pos_weight = None
    if cfg.get("imbalance") == "class_weight":
        pos_weight = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))

    pipe = build_pipeline(
        str(cfg.get("model", "lightgbm")),
        params=dict(cfg.get("params") or {}),
        seed=int(cfg.get("seed", 0)),
        pos_weight=pos_weight,
        drop_protected=True,
        engineered=True,
    )

    folds = int(cfg.get("cv_folds", 5))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(cfg.get("seed", 0)))
    oof = np.asarray(cross_val_predict(pipe, x_train, y_train, cv=cv, method="predict_proba"))[:, 1]

    method = str(cfg.get("calibration", "isotonic")).lower()
    calibrator: Any | None
    if method == "none":
        calibrator = None
    elif method == "sigmoid":
        logistic = LogisticRegression().fit(oof.reshape(-1, 1), np.asarray(y_train))
        calibrator = SigmoidCalibrator(logistic)
    elif method == "isotonic":
        calibrator = IsotonicCalibrator(IsotonicRegression(out_of_bounds="clip").fit(oof, np.asarray(y_train)))
    else:
        raise ValueError(f"unknown calibration method {method!r}; use isotonic | sigmoid | none")

    provisional = Artifact(pipeline=pipe, threshold=0.5, metadata={}, calibrator=calibrator)
    cal_prob = oof if calibrator is None else np.clip(calibrator.predict(oof), 0.0, 1.0)
    threshold = best_f1_threshold(np.asarray(y_train), cal_prob)

    pipe.fit(x_train, y_train)
    test_prob = predict_probability(provisional, x_test)
    metrics = compute_metrics(np.asarray(y_test), test_prob, threshold)

    sizes = {
        "train": int(len(train)),
        "test": int(len(test)),
        "test_positives": int(test["default"].sum()),
        "cv_folds": folds,
    }
    return pipe, calibrator, threshold, {"metrics": metrics, "sizes": sizes, "data_sha256": sha256(xls)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/serve.yaml")
    ap.add_argument("--out", default=None, help="override the artifact path from the config")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    out = Path(args.out or cfg.get("output", "artifacts/model.joblib"))
    out.parent.mkdir(parents=True, exist_ok=True)

    pipeline, calibrator, threshold, measured = build(cfg)
    metadata: dict[str, Any] = {
        "kind": "served-refit",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "model": str(cfg.get("model", "lightgbm")),
        "threshold": float(threshold),
        "params": dict(cfg.get("params") or {}),
        "imbalance": cfg.get("imbalance"),
        "calibration": cfg.get("calibration"),
        "input_schema": list(REQUIRED_INPUTS),
        "protected_attributes": "excluded (SEX/EDUCATION/MARRIAGE/AGE are dropped in training and refused by the API)",
        "versions": _versions(),
        **measured,
        "headline_reference": {
            "source": "reports/results.md",
            "note": (
                "the published 0.557 +/- 0.001 PR-AUC is the tuned + calibrated pipeline; this "
                "artifact is a fixed-hyper-parameter refit, so its metrics are not that number"
            ),
        },
    }

    joblib.dump(
        {"pipeline": pipeline, "calibrator": calibrator, "threshold": threshold, "metadata": metadata},
        out,
    )
    (out.parent / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Re-load the artifact the way the service will, and check the round-trip is lossless.
    # If the reloaded threshold differs, the export is broken -- better to fail here than to
    # serve a model whose documented threshold is not the one it uses.
    reloaded = load_artifact(out)
    if reloaded.threshold != float(threshold):
        raise RuntimeError(f"artifact round-trip changed the threshold: {threshold} -> {reloaded.threshold}")

    n = measured["sizes"]["test"]
    print(f"artifact  {out}")
    folds = measured["sizes"]["cv_folds"]
    print(f"threshold {threshold:.4f}  (chosen on out-of-fold train predictions, {folds}-fold)")
    print(f"test      {n} rows, {measured['sizes']['test_positives']} positives (scored once)")
    for key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier", "ece", "log_loss"):
        print(f"  {key:10s} {measured['metrics'][key]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
