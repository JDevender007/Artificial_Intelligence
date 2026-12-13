"""Build the served two-tower artifact and measure it through the serving code path.

    python scripts/export_model.py --config configs/serve.yaml

Steps, in order, with nothing hidden:

1. build the MovieLens-1M dataset exactly as the experiment does (``data/`` is gitignored, so the
   5.8 MB zip is downloaded from GroupLens on a clean checkout);
2. train the served model (``two_tower_pp``, seed 0) with the committed ``configs/ml1m.yaml`` -
   same epochs, same validation early stopping, same validation-chosen popularity-prior weight;
3. write the ``serve/`` directory with the experiment's own ``export_serving`` (checkpoint, item
   vectors, one user vector per user, prior, seen lists);
4. **score that directory through ``movierec.serving.Recommender``** - the class the API uses - on
   the test users, and write the result to ``metrics.json`` next to it.

Step 4 is the point: the published headline is a mean over three seeds computed by the experiment,
while this measures one seed through the serving path. Both are stored, and the model card compares
them instead of treating one as the other.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from movierec.config import load_config  # noqa: E402
from movierec.data import build_dataset, summary  # noqa: E402
from movierec.experiment import build_model, export_serving  # noqa: E402
from movierec.metrics import EvalResult, head_items, recall_ndcg, summarize  # noqa: E402
from movierec.models import known_items, pick_device  # noqa: E402
from movierec.serving import Recommender  # noqa: E402
from movierec.utils import get_logger, set_seed, write_json  # noqa: E402

log = get_logger()


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _committed_row(results_jsonl: Path, model: str, seed: int) -> dict[str, Any]:
    """Copy the committed row for (model, seed) verbatim. No arithmetic, no rounding, no edits."""
    if not results_jsonl.is_file():
        return {"available": False, "source": str(results_jsonl)}
    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("model") == model and row.get("seed") == seed:
            return {"available": True, "source": str(results_jsonl), "row": row}
    return {"available": False, "source": str(results_jsonl)}


def _evaluate_serving(rec: Recommender, ds: Any, ks: list[int], test_targets: dict[int, np.ndarray],
                      cold_items: np.ndarray) -> tuple[EvalResult, float]:
    """Rank every test user through ``Recommender`` and score it with the experiment's own metrics."""
    users = np.array(sorted(test_targets), dtype=np.int64)
    kmax = max(ks)
    topk = np.zeros((len(users), kmax), dtype=np.int64)
    t0 = time.perf_counter()
    for n, u in enumerate(users):
        hits = rec.recommend_indices(int(ds.user_raw[u]), kmax)
        topk[n, :len(hits)] = [i for i, _ in hits]
    ms_per_user = (time.perf_counter() - t0) * 1000 / max(len(users), 1)

    targets = [test_targets[int(u)] for u in users]
    recall, ndcg = {}, {}
    for k in ks:
        recall[k], ndcg[k] = recall_ndcg(topk, targets, k)
    cold_set = set(cold_items.tolist())
    hits_cold: dict[int, tuple[int, int]] = {}
    for k in ks:
        hits = total = 0
        for n, t in enumerate(targets):
            ct = [i for i in t if i in cold_set]
            if ct:
                total += len(ct)
                hits += int(np.isin(ct, topk[n, :k]).sum())
        hits_cold[k] = (hits, total)
    return EvalResult(users=users, topk=topk, recall=recall, ndcg=ndcg, hits_cold_items=hits_cold), ms_per_user


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/serve.yaml")
    args = ap.parse_args()

    serve = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    exp_path = Path(serve.get("experiment", "configs/ml1m.yaml"))
    model_name = str(serve.get("model", "two_tower_pp"))
    seed = int(serve.get("seed", 0))
    ks = [int(k) for k in serve.get("ks", [10, 20, 50])]
    out = Path(serve.get("out", "artifacts/serve"))

    cfg = load_config(exp_path)
    log.info("config %s: serve %s seed %d, ks %s", exp_path, model_name, seed, ks)

    t0 = time.perf_counter()
    ds = build_dataset(cfg.data)
    log.info("data: %s", summary(ds))
    device = pick_device(cfg.train.device)
    set_seed(seed)

    ctx = {
        "val_targets": ds.targets("val"), "val_seen": ds.seen_matrix("train"),
        "test_targets": ds.targets("test"), "test_seen": ds.seen_matrix("train", "val"),
        "head": head_items(ds.item_counts("train")), "cold_items": np.flatnonzero(~known_items(ds)),
    }
    model = build_model(model_name, ds, cfg, device)
    k_main = cfg.eval.k_main

    def val_metric(score_fn: Any) -> float:
        from movierec.metrics import evaluate

        return float(evaluate(score_fn, ctx["val_targets"], ctx["val_seen"], [k_main]).recall[k_main].mean())

    info = model.fit(val_metric)
    info.pop("history", None)
    if model.cfg.pop_prior_grid:
        from movierec.experiment import select_prior

        info |= select_prior(model, ctx["val_targets"], ctx["val_seen"], model.cfg.pop_prior_grid)
    log.info("fit: best epoch %s, %.1f s, prior alpha %s", info.get("best_epoch"),
             info.get("train_seconds", 0.0), info.get("prior_alpha"))

    export_serving(model, ds, out)
    log.info("exported %s", out)

    rec = Recommender(out)
    res, ms_per_user = _evaluate_serving(rec, ds, ks, ctx["test_targets"], ctx["cold_items"])
    served = summarize(res, ks, ds.n_items, ctx["head"])
    for k in ks:
        hits, total = res.hits_cold_items[k]
        served[f"cold_item_recall@{k}"] = hits / total if total else float("nan")
    log.info("serving: recall@%d %.4f, ndcg@%d %.4f, %.1f ms/user", ks[0], served[f"recall@{ks[0]}"],
             ks[0], served[f"ndcg@{ks[0]}"], ms_per_user)

    metrics: dict[str, Any] = {
        "model": model_name,
        "seed": seed,
        "serving": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in served.items()},
        "prior_alpha": rec.prior_alpha,
        "train": {k: info.get(k) for k in ("best_epoch", "epochs_run", "train_seconds", "best_val",
                                           "prior_val_recall@10")},
        "eval_ms_per_user": round(ms_per_user, 3),
        "n_catalogue_items": ds.n_items,
        "committed_seed0": _committed_row(Path("reports/kaggle_t4/results.jsonl"), model_name, seed),
        "measured_on": ("the test users of the committed split, ranked through movierec.serving.Recommender "
                        "(seen items removed, validation-chosen prior applied)"),
    }
    serve_files = {p.name: {"bytes": p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()}
    metadata = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "data": summary(ds),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "device": str(device)},
        "source_config": str(exp_path),
        "files": serve_files,
        "note": ("the served model is two_tower_pp seed 0 rebuilt from the committed config; "
                 "metrics.serving was measured through the serving path, metrics.committed_seed0 is the "
                 "committed per-seed row copied unchanged"),
    }
    write_json(metrics, out / "metrics.json")
    write_json(metadata, out / "metadata.json")

    print(f"artifact      {out} ({sum(v['bytes'] for v in serve_files.values()) / 1e6:.1f} MB, "
          f"{len(serve_files)} files)")
    print(f"served        recall@10 {served['recall@10']:.4f}  recall@20 {served['recall@20']:.4f}  "
          f"ndcg@20 {served['ndcg@20']:.4f}  coverage@20 {served['coverage@20']:.4f}")
    committed = metrics["committed_seed0"]
    if committed["available"]:
        row = committed["row"]
        print(f"committed     recall@10 {row['recall@10']:.4f}  recall@20 {row['recall@20']:.4f}  "
              f"ndcg@20 {row['ndcg@20']:.4f}  coverage@20 {row['coverage@20']:.4f}  "
              f"(seed {seed}, same config)")
    print(f"latency       {ms_per_user:.2f} ms per user (single process, {len(res.users)} users)")
    print(f"total         {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
