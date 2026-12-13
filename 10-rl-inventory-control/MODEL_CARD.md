# Model card — `rl-inventory-control` policy service

This service runs the **tuned classical policies** from [`10-rl-inventory-control`](../README.md) on the
custom `Inventory-v0` environment: order-up-to base-stock, (s, S), and the weekday-aware (q, batch)
policy. It answers "what should the shop order today?" for a given inventory state, and it can simulate a
full 91-day episode under any of them. It is not an RL agent.

That is the honest split the results force. The committed headline is that **no RL agent beats the
informed heuristic**: SB3 PPO earns 2,326 ± 5 and the tuned weekday (s, S) earns 2,331 (a single
deterministic policy), a statistical tie (paired diff −4.9, 95% CI [−16.4, +7.0]). The RL weights from
that Kaggle CPU run were never committed (`*.pt` is gitignored) and need torch, so nothing learned is
served here. The winner that needs no weights is.

Every served number below was reproduced by `scripts/export_model.py` through
`rlinv.service.InventoryPolicyService` — the same class the API calls — on the same 50 held-out episode
seeds (100000–100049) as the committed run, and written to `artifacts/metrics.json`. Reproduction is
exact to the cent; the build fails if it ever stops being so.

## What is served

| | |
|---|---|
| Component | `rlinv.service.InventoryPolicyService` over `rlinv.heuristics` factories + `rlinv.envs.InventoryEnv` |
| Policies | `base_stock` (S=50), `sS` (s=38, S=70), `dow_sS` (q=0.8, batch=35) — default `dow_sS` |
| Weekday reorder points (dow_sS) | Mon–Sun: 28, 31, 36, 43, 46, 41, 32 (q-quantile of 3-day Poisson demand), order up to reorder + 35 |
| Order sizes | 0, 5, 10, …, 40 (nearest allowed size, ties down) |
| Environment | 91-day horizon, 2-day lead time, capacity 60, price 5 / unit cost 2 / fixed cost 10 / holding 0.1 / stockout penalty 3 |
| Artifact | `artifacts/`: `policy.json` (parameters + environment + reorder levels), `metadata.json`, `metrics.json` — 5.0 KB, no weights |
| Confidence threshold | **none** — deterministic rules (see below) |
| Latency | ~5 ms per simulated 91-day episode (150 episodes in ~0.7 s); order decisions are sub-millisecond |
| Version | `policy-<first 12 hex of the policy SHA-256>`, e.g. `policy-32df040bdb3c` |

`/predict` returns the chosen action and quantity plus the reorder point / order-up-to level that produced
it, so every decision is auditable against the rule. `/simulate` runs the real environment dynamics
(arrivals, capacity waste, Poisson demand, lost sales, costs) and reports profit, fill rate, orders
placed, lost sales and ending stock.

### What is *not* served

| Not served | Why | Committed held-out result (50 episodes, mean ± std over 5 training seeds) |
|---|---|---|
| Scratch DQN (`dqn`) | torch network; weights gitignored, produced on Kaggle CPU | 2,209 ± 103 |
| Scratch DQN ablations | same | no-double 2,244 ± 71; no-target −2,346 ± 815 (collapse) |
| SB3 DQN | stable-baselines3; same weight problem | 2,230 ± 47 |
| SB3 PPO | stable-baselines3; same weight problem | 2,326 ± 5 |
| CartPole-v1 sanity runs | the transfer check for the learners, not an inventory endpoint | — |

Those rows are copied unedited from `reports/kaggle_cpu/results.json` into `metrics.json` under
`committed_rl`, as context for the tie the served policy sits in. Retraining any of them is one command
(`scripts/run_experiment.py --config configs/main.yaml`) on CPU.

## Reproduced held-out scores of the served policies

Measured by the exporter on every build, over the identical held-out seeds as the committed run:

| policy | mean profit / episode | committed | diff | fill rate (demand-weighted) | orders / episode |
|---|---|---|---|---|---|
| `base_stock` (S=50) | 1,768.038 | 1,768.038 | 0.0000 | 0.9904 | 89.1 |
| `sS` (s=38, S=70) | 2,261.962 | 2,261.962 | 0.0000 | 0.9788 | 26.0 |
| `dow_sS` (q=0.8, batch=35) | **2,331.088** | **2,331.088** | 0.0000 | 0.9892 | 25.5 |

The parameters were grid-tuned on 30 separate training episodes (seeds 200000+) and never saw the
held-out seeds — the same protocol as the report. Note the fill-rate lesson from the report survives
serving: the losing `base_stock` policy orders almost every day (89 orders/episode, paying the fixed
cost each time) and still posts a 0.990 fill rate. Fill rate measures service, not profit; random
ordering reaches 0.992 while losing money.

## Why there is no confidence threshold

Like the P08/P09 sidecars, these policies are total functions of the state: order iff the inventory
position (on hand + pipeline) is below the reorder point, then order up to the level, rounded to the
nearest allowed size. There is no score and no abstention knob to calibrate. The operating point that
*was* chosen — by grid search on tuning seeds, validated on held-out seeds — is the parameter list
itself, and `/model` reports `confidence_threshold: null` rather than dressing a rule up as a cutoff.

## Limits

- **Synthetic demand.** Poisson demand with a fixed weekday multiplier, fixed costs and a 2-day lead
  time. Nothing here has met a real shop. Pointing `dow_sS` at real demand needs the demand model
  re-estimated — the policy *knows the true demand model* by construction (it is the informed baseline
  in the report), which a real deployment would have to estimate from data.
- **No adaptation.** Parameters are frozen at the tuned point. If lead time, capacity or costs drift,
  the levels in `policy.json` are wrong until someone re-tunes and re-exports; the load-time check only
  guarantees the levels match the *stored* environment, not tomorrow's.
- **Discrete sizes, tiny state.** Orders are one of 9 sizes for one item. Multi-item, perishable or
  capacity-coupled problems are out of scope.
- **The RL tie is simulator-bound.** PPO matching `dow_sS` here says nothing about either policy under
  demand the simulator did not generate.
- **No authentication, no rate limit.** A decision endpoint for your own planner; put your gateway in
  front of it.

## Data, licence, privacy

- **No dataset.** The environment is simulated from constants in `rlinv.envs.InventoryParams`; there is
  nothing to license, leak or de-identify. Episode seeds are integers the caller chooses.
- **Code licence: MIT.** Gymnasium is MIT; SB3 (not served) is MIT.
- **Logs:** one JSON line per request; `/predict` adds the order quantities and policies, `/simulate`
  adds seeds and policies. Inventory states are operational data — no user content is involved, but
  treat order quantities as business-sensitive if you log centrally.

## Intended use

A deterministic ordering policy and simulator for the `Inventory-v0` shop: embed it in front of a
planner that needs a defensible rule ("order up to 81 on a Friday when position is 35"), or use
`/simulate` to sanity-check a demand scenario before handing it to a heavier optimizer. It is also the
regression harness for the report's headline: one export re-runs the held-out evaluation and fails
loudly if the tie stops reproducing.

Out of scope: serving the RL agents, learning from live data, multi-item replenishment, and any claim
about real-world profit.

## Reproduction

```bash
python scripts/export_model.py --config configs/serve.yaml   # writes policy/metadata/metrics, re-runs 150 held-out episodes
uvicorn rlinv.api:app                                        # reads RLINV_ARTIFACT (default artifacts/)
python -m pytest -q                                          # 56 tests, CPU, no GPU (the DQN tests need torch, installed via requirements-ci)
```

The artifact is byte-identical across rebuilds — the version is a hash of the policy, not a timestamp —
verified by re-exporting and diffing all three files. If a number here and a number in `metrics.json`
disagree, the artifact is newer and the card is stale.
