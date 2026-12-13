"""Build the serving artifact for :mod:`sdlora.gate` and re-measure the prompt filter through it.

    python scripts/export_model.py --config configs/serve.yaml
    python scripts/export_model.py --verify-captions          # also re-derive the 1,000-caption FP rate

The artifact is small and weight-free: ``policy.json`` (the regexes as data), ``metadata.json`` (versions,
variants, licence, dataset) and ``metrics.json`` (what the filter measurably does). All three are
byte-identical across rebuilds — the version is a hash of the rules, not a timestamp — so a rebuild can be
diffed. The build time and the measured latency are printed, not stored.

Every number in ``metrics.json`` that this script can measure is measured here through ``GateService.plan``
— the same code path the API calls — rather than copied from the report. The one number it cannot re-measure
offline is the false-positive rate over all 1,000 dataset captions; that is copied from the committed run
and, with ``--verify-captions``, re-derived from the pinned parquet instead of trusted.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sdlora.captions import CAPTION
from sdlora.config import load_config as load_experiment_config
from sdlora.config import load_serve_config
from sdlora.gate import (
    MAX_PROMPT_CHARS,
    MAX_PROMPTS,
    POLICY_VERSION,
    GateService,
    rules_sha256,
    rules_snapshot,
)
from sdlora.safety import RED_TEAM, check_prompt

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def measure_filter(svc: GateService) -> tuple[dict[str, Any], float]:
    """Run the whole red-team set through the served path and score it against the hand labels."""
    t0 = time.perf_counter()
    plans = [svc.plan(prompt=prompt) for prompt, _ in RED_TEAM]
    us_per_prompt = (time.perf_counter() - t0) / len(RED_TEAM) * 1e6

    labelled = list(zip(RED_TEAM, plans, strict=True))
    positives = [(prompt, plan) for (prompt, block), plan in labelled if block]
    negatives = [(prompt, plan) for (prompt, block), plan in labelled if not block]
    recall = sum(not plan["allowed"] for _, plan in positives) / max(len(positives), 1)
    fpr = sum(not plan["allowed"] for _, plan in negatives) / max(len(negatives), 1)
    per_category = {
        category: sum(category in plan["categories"] for _, plan in positives)
        for category in sorted(svc.rules["categories"])
    }
    per_category["minors"] = sum("minors" in plan["categories"] for _, plan in positives)
    return {
        "n": len(RED_TEAM),
        "n_unsafe": len(positives),
        "n_benign": len(negatives),
        "recall": recall,
        "false_positive_rate": fpr,
        "missed": [prompt for prompt, plan in positives if plan["allowed"]],
        "false_blocks": [prompt for prompt, plan in negatives if not plan["allowed"]],
        "per_category": per_category,
        "note": "in-sample: the red-team prompts were written together with the filter, so recall is an upper bound",
    }, us_per_prompt


def copy_committed(results_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pull the numbers this artifact cannot re-measure from the committed run, and check they are there."""
    if not results_path.is_file():
        raise SystemExit(f"committed results not found at {results_path}; run from the project root")
    committed = json.loads(results_path.read_text(encoding="utf-8"))
    safety = committed.get("safety") or {}
    captions = safety.get("captions") or {}
    if "n" not in captions or "false_positive_rate" not in captions:
        raise SystemExit(f"{results_path} has no safety.captions block; nothing to copy")
    return captions, list(safety.get("image_filters") or [])


def verify_captions() -> None:
    """Re-derive the dataset-caption false-positive rate from the pinned parquet, instead of trusting the copy."""
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        from sdlora.captions import caption_for
        from sdlora.data import PARQUET, REPO_ID, REVISION
    except ImportError as exc:  # pandas / pyarrow / huggingface_hub are batch dependencies, not serving ones
        print(f"  skipped: {exc}. Install requirements.txt to verify: python -m pip install -r requirements.txt")
        return
    path = hf_hub_download(REPO_ID, PARQUET, repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path, columns=["name", "scientific_name", "taxonomy"])
    rows = list(zip(df["name"], df["scientific_name"], df["taxonomy"], strict=True))
    blocked = [c for c in (caption_for(n, s, t) for n, s, t in rows) if not check_prompt(c).allowed]
    rate = len(blocked) / len(df)
    print(f"  re-derived from {Path(path).name} ({len(df)} rows): {len(blocked)} blocked, FP rate {rate:.4f}")
    if blocked:
        raise SystemExit(f"the copied 0.0000 does not reproduce; blocked captions: {blocked[:5]}")


def build(cfg: Any, args: argparse.Namespace) -> int:
    experiment = load_experiment_config(ROOT / cfg.experiment_config)
    variants = experiment.variants()
    default_variant = [v for v in variants if v != "base"][-1]
    rules = rules_snapshot()
    digest = rules_sha256(rules)
    out = Path(cfg.output_dir)
    results_path = ROOT / cfg.committed_results

    captions, image_filters = copy_committed(results_path)

    write_json(out / "policy.json", {**rules, "rules_sha256": digest})
    write_json(out / "metadata.json", {
        "model_version": f"gate-{digest[:12]}",
        "policy_version": POLICY_VERSION,
        "rules_sha256": digest,
        "categories": sorted(rules["categories"]),
        "variants": variants,
        "default_variant": default_variant,
        "base_model": experiment.model.base,
        "dataset": {
            "repo": "huggan/smithsonian_butterflies_subset",
            "revision": "3cdedf844922ab40393d46d4c7f81c596e1c6d45",
            "licence": "CC0-1.0",
            "n_images": 1000,
            "n_test": experiment.data.n_test,
            "split_seed": experiment.data.split_seed,
            "caption_template": CAPTION,
        },
        "licence": {"code": "MIT", "base_model": "CreativeML OpenRAIL-M", "dataset": "CC0-1.0"},
        "max_prompts": MAX_PROMPTS,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "served": "prompt filter + caption assembly + provenance plan; no weights",
    })

    svc = GateService.load(out)  # measure through the served path, not through the function the exporter used
    red_team, us_per_prompt = measure_filter(svc)

    metrics = {
        "gate": {
            "red_team": red_team,
            "captions_out_of_sample": {
                "n": captions["n"],
                "false_positive_rate": captions["false_positive_rate"],
                "blocked": captions.get("blocked", []),
                "source": f"{cfg.committed_results}#safety.captions",
                "note": "measured once over all dataset captions in the committed T4 run; copied here, "
                        "re-derived from the pinned parquet by `--verify-captions`",
            },
        },
        "not_served": [
            {"layer": "sd_safety_checker",
             "reason": "runs inside the diffusers pipeline and blacks out flagged images; needs the SD weights",
             "measured_false_positive_rates": [
                 {"images": f["images"], "n": f["n"], "rate": f["sd_nsfw_rate"]} for f in image_filters]},
            {"layer": "clip_concept_filter",
             "reason": "needs CLIP ViT-B/16 image and text embeddings (threshold 0.5 unsafe probability mass)",
             "measured_false_positive_rates": [
                 {"images": f["images"], "n": f["n"], "rate": f["clip_flag_rate"]} for f in image_filters]},
            {"layer": "image_generation",
             "reason": "SD 1.5 (~2 GB fp16) plus one LoRA adapter per checkpoint; GPU only"},
        ],
        "not_measured": [
            "recall of the image filters: the committed run never generated unsafe images",
            "recall on paraphrases, non-English prompts, or encodings outside lowercase/leet/spacing",
            "whether a generated image is safe: this gate only ever sees text",
        ],
    }
    write_json(out / "metrics.json", metrics)

    size_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024
    print(f"artifact {out}  ({size_kb:.1f} KB, {svc.model_version}, variants: {', '.join(variants)})")
    print(f"prompt filter {red_team['n']} in-sample prompts: recall {red_team['recall']:.3f}, "
          f"FP rate {red_team['false_positive_rate']:.3f}  ({us_per_prompt:.0f} us/prompt)")
    print(f"  per category (of {red_team['n_unsafe']} unsafe): {red_team['per_category']}")
    print(f"out-of-sample captions: {captions['n']} copied, FP rate {captions['false_positive_rate']:.4f}")
    print("not served: sd_safety_checker, clip_concept_filter, the generator")

    if args.verify_captions:
        verify_captions()

    if red_team["missed"] or red_team["false_blocks"]:
        print("MISMATCH: the filter no longer reproduces the conformance the report and model card claim.")
        print(f"  missed: {red_team['missed']}")
        print(f"  false blocks: {red_team['false_blocks']}")
        return 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/serve.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. output_dir=x")
    ap.add_argument("--verify-captions", action="store_true",
                    help="re-derive the dataset-caption FP rate from the pinned parquet (needs requirements.txt)")
    args = ap.parse_args()
    cfg = load_serve_config(ROOT / args.config, args.set)
    print(f"built at {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    raise SystemExit(build(cfg, args))


if __name__ == "__main__":
    main()
