# Runbook — `rl-inventory-control` policy service

Endpoints, deployment, rollback, monitoring and failure modes for `rlinv.api`. The model card
([`MODEL_CARD.md`](../MODEL_CARD.md)) explains the policies and what is not served; this file is about
keeping the service running.

## What runs

`uvicorn rlinv.api:app`, one process, CPU only. Startup imports numpy/scipy/gymnasium (~2 s) and reads
three JSON files (`policy.json`, `metadata.json`, `metrics.json`, 5.0 KB total), then recomputes the
weekday reorder levels from the stored environment parameters and refuses to start if they disagree.
No torch, no database, no GPU, no outbound call. Actions and simulations are stateless: each call
builds its own throwaway environment, so concurrent requests cannot interfere.

| endpoint | purpose | healthy answer |
|---|---|---|
| `GET /health` | liveness. Never touches the artifact, so a bad volume cannot fail it | 200 `{"status":"ok"}` |
| `GET /ready` | readiness. 503 with the reason until the artifact loads and validates | 200 with `policies`, `default_policy`, `order_sizes` |
| `GET /model` | policies + parameters, environment economics, measured metrics, the un-served RL rows | 200 |
| `POST /predict` | 1–16 inventory states → order action + quantity per state, with the reorder point that decided it | 200 |
| `POST /simulate` | 1–16 episode seeds (optionally per policy) → one 91-day episode outcome each | 200 |

Point `livenessProbe` at `/health` and `readinessProbe` at `/ready`.

## Deploy

```bash
python scripts/export_model.py --config configs/serve.yaml   # artifact (5.0 KB; re-runs 150 episodes)
docker compose build                                          # image, torch-free
docker compose up -d
curl localhost:8000/ready
```

The artifact is not in the image; compose mounts `./artifacts` read-only. In production mount the same
three files from a volume or object storage. They are written together by one export; `metadata.json`
names the policy hash (`policy-<12 hex>`), so mixing two exports fails loudly at startup.

Environment:

| variable | default | meaning |
|---|---|---|
| `RLINV_ARTIFACT` | `artifacts` | artifact directory |
| `LOG_LEVEL` | `INFO` | JSON log level |

## Configuration decisions

- **The parameters are data, the rules are code.** Reorder levels, the tuned (q, batch)/(s, S)/S values
  and the environment economics live in `policy.json` and are hash-checked at load; the decision logic
  (`rlinv.heuristics`, `rlinv.envs`) is code. Re-tuning means editing nothing by hand: fix the committed
  results the exporter copies from, or re-run the grid search in `rlinv.heuristics.tune`, then re-export
  and read the diff. Hand-editing `policy.json` levels is refused at startup.
- **`/predict` decides, `/simulate` evaluates.** `/predict` touches no randomness — the same state
  always yields the same order. `/simulate` is deterministic per seed, so a seed is a reproducible
  scenario, not a dice roll: seeds 100000–100049 are the report's held-out set.
- **Default policy is `dow_sS`.** Omit `policy` to get the weekday-aware rule; ask for `base_stock` or
  `sS` explicitly to compare (the report's point: the static policies leave money on the weekend peak).

## Rollback

Two independent parts:

1. **Code:** redeploy the previous image tag. The image holds no state.
2. **Artifact:** point `RLINV_ARTIFACT` at the previous directory and restart. `model_version`
   (`policy-<hash>`) in `/ready` shows exactly which parameters are live.

A bad artifact (edited levels, mismatched version) fails at startup with a message naming the file, and
`/health` stays 200 — so the pod is not rescheduled into a crash loop while you fix the volume.

## Monitoring

| signal | where | alert when |
|---|---|---|
| ready | `/ready` status | non-200 for 2 min (artifact gone or inconsistent) |
| 5xx rate | proxy / structured logs (`status >= 500`) | >1% over 5 min |
| latency | log field `duration_ms` | p95 > 50 ms on `/simulate` (~5 ms/episode is normal; `/predict` is sub-ms) |
| zero-order rate | log field `orders` (predict) | a long run of all-zero orders — either stock is genuinely ample or callers are sending a wrong `position` (e.g. pipeline omitted) |
| 422 rate | log field `status` | >5% — clients sending the wrong pipeline length for the lead time, >16 states, or `sb3_ppo` (not served) |
| profit drift | your own sampling of `/simulate` on fixed seeds | a fixed seed's profit changes between deploys without a policy-hash change — dynamics code moved |

The service logs one JSON line per request: `request_id`, `method`, `path`, `status`, `duration_ms`;
`/predict` adds the order quantities and policies, `/simulate` adds seeds and policies. Order quantities
are operational data — fine to log internally, worth a thought before shipping logs off-site.

Not measured at runtime: whether the *real* shop would have profited. The simulator is the ground truth
here by construction (see the model card's Limits).

## Failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503 "metadata.json is missing" | volume not mounted / wrong `RLINV_ARTIFACT` | fix the mount; `/health` stays 200 |
| `/ready` 503 "policy.json is missing" | partial copy | copy all three files from one export |
| `/ready` 503 "does not match the env parameters" | weekday levels edited, or env economics edited without recomputing levels | re-export; never hand-edit levels |
| `/ready` 503 "hashes to policy-…" | `metadata.json` from a different policy version | re-export the pair together |
| `/predict` 422 "pipeline must be 2 non-negative ints" | caller assumed a different lead time, or sent scalars | send one slot per lead-time day, soonest first |
| `/predict` 422 "unknown policy 'sb3_ppo'" | the RL agents are not served | use `base_stock`, `sS` or `dow_sS` (the metrics in `/model` show what serving them would have scored) |
| `/predict` 422 `min_length`/`max_length` | 0 or 17+ states | batch in 16s |
| `/simulate` profit differs from the report for seed 100000 | wrong policy, or env params changed in the artifact | check `policy` (default `dow_sS`) and `/ready`'s `model_version` against `metrics.json` |
| everything orders 0 | states arrive with position above every reorder point, or weekday stuck at 0 | spot-check with `/model`'s reorder points; Monday's is 28, Friday's 46 |
| latency on `/simulate` jumps | CPU contention (a batch of 16 episodes is ~80 ms of pure Python) | raise the CPU share or shrink batches |

## Reproduce the served numbers

```bash
python scripts/export_model.py --config configs/serve.yaml
cat artifacts/metrics.json
```

The export copies the tuned parameters from `reports/kaggle_cpu/results.json`, derives the weekday
levels from `InventoryParams`, then re-runs the 50 held-out episodes per policy through
`InventoryPolicyService` and fails if any reproduced mean differs from the committed one by more than
0.01. Rebuilds are byte-identical. If the model card and `metrics.json` disagree after a re-export, the
model card is stale; the artifact wins.
