"""Build the serving artifact for :mod:`rlinv.service` and re-measure the tuned policies through it.

    python scripts/export_model.py --config configs/serve.yaml

The artifact is weight-free: ``policy.json`` (tuned parameters + environment + weekday reorder levels),
``metadata.json`` and ``metrics.json``. All three are byte-identical across rebuilds — the version is a
hash of the policy, not a timestamp.

The tuned parameters and the committed held-out scores are read from
``reports/kaggle_cpu/results.json`` (the reported Kaggle CPU run), never re-tuned here. Every served
policy is then re-evaluated through ``InventoryPolicyService`` on the same 50 held-out seeds
(100000–100049) as the committed run; the build fails if a reproduced mean profit differs from the
committed ``final_mean`` by more than a cent, so the artifact can never silently drift from the report.
The RL rows (scratch DQN, SB3 DQN/PPO) are copied into the metrics as context — they are not served.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rlinv.envs import ENV_ID, InventoryParams
from rlinv.heuristics import dow_levels
from rlinv.service import (
    DEFAULT_POLICY,
    MAX_STATES,
    POLICY_VERSION,
    InventoryPolicyService,
    load_serve_config,
    policy_digest,
)

ROOT = Path(__file__).resolve().parents[1]
SERVED = ("base_stock", "sS", "dow_sS")
RL_ROWS = ("dqn", "dqn_nodouble", "sb3_dqn", "sb3_ppo")
TOLERANCE = 0.01  # currency units on a mean profit of ~2,300


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def committed_summary(results_path: Path) -> dict[str, Any]:
    if not results_path.is_file():
        raise SystemExit(f"committed results not found at {results_path}; run from the project root")
    committed = json.loads(results_path.read_text(encoding="utf-8"))
    summary = (committed.get(ENV_ID) or {}).get("summary") or {}
    missing = [n for n in (*SERVED, *RL_ROWS) if n not in summary]
    if missing:
        raise SystemExit(f"{results_path} has no Inventory-v0 summary rows for: {missing}")
    return summary


def build_policy(summary: dict[str, Any]) -> dict[str, Any]:
    params = InventoryParams()
    policies: dict[str, Any] = {}
    for name in SERVED:
        tuned = dict(summary[name].get("params") or {})
        if not tuned:
            raise SystemExit(f"committed summary row {name!r} carries no tuned params; nothing to serve")
        spec: dict[str, Any] = {"params": tuned}
        if name == "dow_sS":
            spec["levels"] = [float(v) for v in dow_levels(params, float(tuned["q"]))]
        policies[name] = spec
    policy: dict[str, Any] = {
        "policy_version": POLICY_VERSION,
        "env_id": ENV_ID,
        "env": params.to_dict(),
        "policies": policies,
        "default_policy": DEFAULT_POLICY,
    }
    policy["policy_sha256"] = policy_digest(policy)
    return policy


def build(cfg: Any, args: argparse.Namespace) -> int:
    summary = committed_summary(ROOT / cfg.committed_results)
    policy = build_policy(summary)
    digest = policy["policy_sha256"]
    out = Path(cfg.output_dir)

    write_json(out / "policy.json", policy)
    write_json(out / "metadata.json", {
        "model_version": f"policy-{digest[:12]}",
        "policy_version": POLICY_VERSION,
        "policy_sha256": digest,
        "env_id": ENV_ID,
        "policies": list(SERVED),
        "default_policy": DEFAULT_POLICY,
        "licence": {"code": "MIT", "gymnasium": "MIT", "data": "simulated; no dataset"},
        "max_states": MAX_STATES,
        "served": "tuned heuristics (base_stock, sS, dow_sS) + episode simulation; no weights",
    })

    svc = InventoryPolicyService.load(out)  # measure through the served path, not the experiment code
    seeds = list(range(cfg.final_seed_base, cfg.final_seed_base + cfg.final_episodes))

    t0 = time.perf_counter()
    measured: dict[str, Any] = {}
    mismatches: list[str] = []
    for name in SERVED:
        row = svc.evaluate_seeds(name, seeds)
        expected = float(summary[name]["final_mean"])
        row["committed_mean_profit"] = expected
        row["diff_vs_committed"] = round(row["mean_profit"] - expected, 6)
        measured[name] = row
        if abs(row["diff_vs_committed"]) > TOLERANCE:
            mismatches.append(f"{name}: reproduced {row['mean_profit']} vs committed {expected}")
    seconds = time.perf_counter() - t0

    committed_rl = {
        name: {
            "n_seeds": summary[name]["n_seeds"],
            "final_mean": summary[name]["final_mean"],
            "final_std": summary[name]["final_std"],
            "ci_low": summary[name]["ci_low"],
            "ci_high": summary[name]["ci_high"],
            "fill_rate": summary[name]["fill_rate"],
        }
        for name in RL_ROWS
    }
    write_json(out / "metrics.json", {
        "served": {
            "policies": measured,
            "evaluation": {
                "seeds": f"{cfg.final_seed_base}..{cfg.final_seed_base + cfg.final_episodes - 1}",
                "episodes_per_policy": cfg.final_episodes,
                "source": f"{cfg.committed_results}#Inventory-v0.summary",
                "note": "heuristic parameters were grid-tuned on seeds 200000+ and scored here on the "
                        "held-out seeds 100000+, exactly as in the committed run",
            },
            "weekday_reorder_points_dow_sS": policy["policies"]["dow_sS"]["levels"],
        },
        "committed_rl": {
            "rows": committed_rl,
            "note": "copied from the committed run; the RL weights were never committed, so these agents "
                    "are context, not served endpoints. Headline: sb3_ppo 2326.159 +- 5.243 ties dow_sS "
                    "2331.088 (paired diff -4.9, 95% CI [-16.4, +7.0] in bootstrap.md).",
        },
        "not_served": [
            {"layer": "scratch_dqn_and_ablations",
             "reason": "torch policy networks; weights are gitignored and were produced on a Kaggle CPU run"},
            {"layer": "sb3_dqn_ppo",
             "reason": "stable-baselines3 agents with the same uncommitted-weights problem"},
            {"layer": "cartpole_v1",
             "reason": "the sanity-check environment, not an inventory decision endpoint"},
        ],
        "not_measured": [
            "performance on real demand: the environment is synthetic (Poisson demand, fixed economics)",
            "robustness to parameter drift (lead time, costs, capacity) beyond the tuned point",
            "whether the RL policies would tie the heuristic outside this simulator",
        ],
    })

    size_kb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1024
    print(f"artifact {out}  ({size_kb:.1f} KB, {svc.model_version}, policies: {', '.join(SERVED)}, "
          f"default {DEFAULT_POLICY})")
    for name in SERVED:
        row = measured[name]
        print(f"  {name}: reproduced mean profit {row['mean_profit']:.3f} "
              f"(committed {row['committed_mean_profit']:.3f}, diff {row['diff_vs_committed']:+.4f}), "
              f"fill {row['fill_rate_demand_weighted']:.4f}, orders/ep {row['mean_orders_per_episode']}")
    print(f"  {cfg.final_episodes} held-out episodes x {len(SERVED)} policies in {seconds:.1f}s")
    print("not served: scratch DQN (+ablations), SB3 DQN/PPO, CartPole")

    if mismatches:
        print("MISMATCH: the served policies no longer reproduce the committed held-out scores:")
        for line in mismatches:
            print(f"  {line}")
        return 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/serve.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. output_dir=x")
    args = ap.parse_args()
    cfg = load_serve_config(ROOT / args.config, args.set)
    print(f"built at {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    raise SystemExit(build(cfg, args))


if __name__ == "__main__":
    main()
