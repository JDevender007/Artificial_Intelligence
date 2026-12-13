"""Build the served load forecaster: SARIMA + empirical 80% intervals, measured on a subset.

Why SARIMA: it is the strongest classical row in the committed backtest (MAE 0.4462 kW over 329
origins), it is deterministic, and it can be refitted from the request's own history — so the
artifact carries a spec, not a checkpoint. The neural models beat it by ~0.009 kW, which the
committed head-to-head report shows is inside the paired-bootstrap interval; shipping weights
that need torch would add ~100 MB to an image for a difference the report already calls a tie.

What this script measures (honestly, and labels):
  * ``served_subset``: SARIMA and seasonal naive over the first ``n_origins`` test origins, using
    the exact serving code path (fresh fit per origin, same fallback);
  * ``committed_full_test``: rows copied from reports/kaggle_cpu/results.csv, unedited, for the
    full 329-origin run;
  * ``intervals``: 10th/90th percentile of ``y - yhat`` per horizon step on those same origins.

    python scripts/export_model.py --config configs/serve.yaml
"""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import statsmodels
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsforecast.backtest import origins as make_origins  # noqa: E402
from tsforecast.config import BacktestConfig, load_config  # noqa: E402
from tsforecast.data import load_splits, split_stats  # noqa: E402
from tsforecast.metrics import mase_scale  # noqa: E402
from tsforecast.serving import (  # noqa: E402
    ForecastBundle,
    ModelSpec,
    _fit_sarima,
    _seasonal_naive,
    sha256_file,
)


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _committed_rows(results_csv: Path, models: tuple[str, ...]) -> dict[str, Any]:
    """Copy the seed-0 full-run rows for ``models``. No arithmetic, no rounding, no edits."""
    rows: dict[str, Any] = {}
    if not results_csv.is_file():
        return {"available": False, "source": str(results_csv)}
    with results_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] in models and row["seed"] == "0":
                rows[row["model"]] = {
                    "mae": float(row["mae"]), "rmse": float(row["rmse"]),
                    "mase": float(row["mase"]), "n_folds": int(row["n_folds"]),
                    "predict_ms_per_origin": float(row["predict_ms_per_origin"]),
                }
    return {"available": bool(rows), "source": str(results_csv), "models": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/serve.yaml")
    args = ap.parse_args()

    serve = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    exp_path = Path(serve.get("experiment", "configs/household_power.yaml"))
    n_origins = int(serve.get("n_origins", 30))
    out_dir = Path(serve.get("out", "artifacts"))

    cfg = load_config(exp_path)
    splits = load_splits(cfg.data)
    y = splits.y
    print(f"series       {len(y):,} hourly points, {y.index[0]} .. {y.index[-1]}")

    bt = BacktestConfig(horizon=cfg.backtest.horizon, stride=cfg.backtest.stride,
                        season=cfg.backtest.season, max_folds=n_origins)
    origin_positions = make_origins(y, splits.test_start, splits.test_end, bt)
    spec = ModelSpec(
        name="sarima",
        window_days=cfg.stat.window_days,
        horizon=cfg.backtest.horizon,
        sarima_order=list(cfg.stat.sarima_order),
        sarima_seasonal=list(cfg.stat.sarima_seasonal),
        season=cfg.backtest.season,
    )
    scale = mase_scale(splits.train.to_numpy(), spec.season)
    print(f"origins      {len(origin_positions)} from {y.index[origin_positions[0]]} "
          f"to {y.index[origin_positions[-1]]}")

    errs: list[list[float]] = []   # rows: origins, cols: horizon steps
    naive_errs: list[list[float]] = []
    abs_err: list[float] = []
    naive_abs: list[float] = []
    sq_err: list[float] = []
    naive_sq: list[float] = []
    fallbacks = 0
    t0 = time.perf_counter()
    for n, pos in enumerate(origin_positions, 1):
        hist = y.iloc[:pos].to_numpy(dtype=float)
        actual = y.iloc[pos:pos + spec.horizon].to_numpy(dtype=float)
        if len(actual) != spec.horizon:
            raise SystemExit(f"origin {pos} leaves {len(actual)} hours, fewer than the horizon")
        yhat, fell_back = _fit_sarima(hist, spec.horizon, spec)
        naive = _seasonal_naive(hist, spec.horizon, spec.season)
        fallbacks += int(fell_back)
        errs.append(list(actual - yhat))
        naive_errs.append(list(actual - naive))
        abs_err.extend(np.abs(actual - yhat).tolist())
        naive_abs.extend(np.abs(actual - naive).tolist())
        sq_err.extend(((actual - yhat) ** 2).tolist())
        naive_sq.extend(((actual - naive) ** 2).tolist())
        if n % 5 == 0 or n == len(origin_positions):
            print(f"  origin {n}/{len(origin_positions)}  {time.perf_counter() - t0:.1f} s")

    err_matrix = np.asarray(errs, dtype=float)
    served = {
        "n_origins": len(origin_positions),
        "horizon": spec.horizon,
        "sarima": {"mae": round(float(np.mean(abs_err)), 6), "rmse": round(float(np.sqrt(np.mean(sq_err))), 6),
                   "mase": round(float(np.mean(abs_err) / scale), 6), "fallbacks": fallbacks},
        "seasonal_naive": {"mae": round(float(np.mean(naive_abs)), 6),
                           "rmse": round(float(np.sqrt(np.mean(naive_sq))), 6),
                           "mase": round(float(np.mean(naive_abs) / scale), 6)},
        "mase_scale": round(scale, 6),
        "measured_on": "first origins of the test period, same ordering as the committed run",
    }
    intervals = {
        "q10": [round(float(v), 6) for v in np.quantile(err_matrix, 0.10, axis=0)],
        "q90": [round(float(v), 6) for v in np.quantile(err_matrix, 0.90, axis=0)],
    }
    print(f"served       MAE {served['sarima']['mae']:.4f} kW  MASE {served['sarima']['mase']:.4f}  "
          f"naive MAE {served['seasonal_naive']['mae']:.4f}  fallbacks {fallbacks}")

    results_csv = Path("reports/kaggle_cpu/results.csv")
    metrics = {
        "served_subset": served,
        "committed_full_test": _committed_rows(results_csv, ("sarima", "seasonal_naive")),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / "model.joblib"
    metadata: dict[str, Any] = {
        "kind": "served-spec",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "model": spec.name,
        "data": {
            "series_rows": int(len(y)),
            "start": str(y.index[0]),
            "end": str(y.index[-1]),
            "raw_zip_sha256": sha256_file(Path(cfg.data.raw_dir) / "household_power.zip"),
            "split": {k: v for k, v in split_stats(splits).items() if k in ("train", "val", "test")},
        },
        "versions": {"python": platform.python_version(), "statsmodels": statsmodels.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "source_config": str(exp_path),
        "note": (
            "the served forecast refits SARIMA on each request; metrics.served_subset was measured "
            "on a subset of test origins, metrics.committed_full_test is copied from the committed "
            "329-origin report unchanged"
        ),
    }
    joblib.dump({"spec": spec.__dict__, "metrics": metrics, "intervals": intervals,
                 "metadata": metadata}, artifact)

    bundle = ForecastBundle.load(artifact)
    # 60 days is more than the model reads; the API caps history at a year.
    smoke = bundle.forecast(y.iloc[origin_positions[-1] - 60 * 24:origin_positions[-1]].tolist())
    if len(smoke["forecast_kw"]) != spec.horizon or len(smoke["interval_80"] or []) != spec.horizon:
        raise SystemExit("artifact round-trip changed the forecast shape")

    print(f"artifact     {artifact} ({artifact.stat().st_size / 1e3:.1f} kB)")
    print(f"interval     q10 {intervals['q10'][0]:+.3f} .. q90 {intervals['q90'][0]:+.3f} kW at h=1")
    print(f"smoke        peak {max(smoke['forecast_kw']):.3f} kW, "
          f"fallback {smoke['fallback_used']}, {len(smoke['forecast_kw'])} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
