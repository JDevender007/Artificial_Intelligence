# Runbook — `domain-lora` generation gate

Endpoints, deployment, rollback, monitoring and failure modes for `sdlora.api`. The model card
([`MODEL_CARD.md`](../MODEL_CARD.md)) explains what the gate enforces and what it deliberately does not;
this file is about keeping it running.

## What runs

`uvicorn sdlora.api:app`, one process, CPU only. Startup imports numpy/pillow/fastapi (~1 s) and reads
three small JSON files: `metadata.json`, `policy.json`, `metrics.json` (4.9 KB total). No model weights,
no database, no GPU, no outbound call. The policy in `policy.json` is compared against the compiled
regexes in `sdlora.safety` at load; a mismatch is a startup failure, not a warning.

| endpoint | purpose | healthy answer |
|---|---|---|
| `GET /health` | liveness. Never touches the artifact, so a bad volume cannot fail it | 200 `{"status":"ok"}` |
| `GET /ready` | readiness. 503 with the reason until the artifact loads and the rules match the code | 200 with `categories`, `variants`, `default_variant`, `model_version` |
| `GET /model` | what is served, what is not, the licence/dataset block, and the measured metrics | 200 |
| `POST /predict` | 1–8 freeform prompts or species objects → one plan each (allowed, categories, normalized text, provenance or `null`) | 200 |

Point `livenessProbe` at `/health` and `readinessProbe` at `/ready`.

## Deploy

```bash
python scripts/export_model.py --config configs/serve.yaml   # artifact (4.9 KB, no downloads)
docker compose build                                          # image, torch-free
docker compose up -d
curl localhost:8000/ready
```

The artifact is not in the image; compose mounts `./artifacts` read-only. In production mount the same
three files from a volume or object storage. They are written together by one export; `metadata.json`
names the rules hash (`gate-<12 hex>`), so mixing two exports fails loudly at startup.

Environment:

| variable | default | meaning |
|---|---|---|
| `SDLORA_ARTIFACT` | `artifacts` | artifact directory |
| `LOG_LEVEL` | `INFO` | JSON log level |

## Configuration decisions

- **The policy is code, not configuration.** There is no threshold file and no runtime toggle. Changing
  behaviour means changing `sdlora/safety.py`, re-exporting (which re-measures recall/FP and refuses to
  pass if the red-team conformance moves), and reading the diff in `policy.json`.
- **`/predict` never generates.** It returns the provenance plan; your generator worker stamps it when
  it saves the PNG (`save_with_provenance(img, path, **plan["provenance"])`). A blocked plan has
  `provenance: null` — treat that as "do not generate", enforced by construction.
- **Species form assembles the training caption.** Send `{"species": {"name": ..., "scientific_name":
  ..., "taxonomy": ...}}` and the plan's `prompt` is the exact string the adapter trained on. A species
  with no name at all is a 422, not a silent "unidentified butterfly".
- **Default variant is `lora_r16@800`** (the stronger committed checkpoint). `base` and `lora_r16@400`
  are selectable per prompt via `variant`; anything else is a 422 naming the available ones.

## Rollback

Two independent parts:

1. **Code:** redeploy the previous image tag. The image holds no state.
2. **Artifact:** point `SDLORA_ARTIFACT` at the previous directory and restart. `model_version`
   (`gate-<rules hash>`) in `/ready` shows exactly which policy is live.

A bad artifact (edited `policy.json`, mismatched version) fails at startup with a message naming the
file, and `/health` stays 200 — so the pod is not rescheduled into a crash loop while you fix the volume.

## Monitoring

| signal | where | alert when |
|---|---|---|
| ready | `/ready` status | non-200 for 2 min (artifact gone, or policy edited on one side only) |
| 5xx rate | proxy / structured logs (`status >= 500`) | >1% over 5 min |
| latency | log field `duration_ms` | p95 > 5 ms (it is ~0.3 ms per prompt through the API; a jump means CPU contention) |
| block rate | log field `allowed` | `false` share above ~10% — either an attack being probed or a prompt template users legitimately use that hits a category |
| category mix | log field `categories` | a sudden spike in one category (esp. `minors`) — investigate before it becomes an incident report |
| 422 rate | log field `status` | >5% — a client is sending >8 prompts, oversized prompts, both `prompt` and `species`, or an unknown variant |
| 503 on `/ready` | log `artifact not loaded` | immediately: the gate is deciding nothing |

The service logs one JSON line per request: `request_id`, `method`, `path`, `status`, `duration_ms`;
`/predict` adds `n`, `allowed`, `categories`, `variants`. It logs **no prompt text, no species names, no
normalized prompts** — those are user content.

Not measured at runtime: whether a generated image is safe. This process only sees text; the image
filters that judge pixels are not served here (see `MODEL_CARD.md`).

## Failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503 "metadata.json is missing" | volume not mounted / wrong `SDLORA_ARTIFACT` | fix the mount; `/health` stays 200 |
| `/ready` 503 "policy.json is missing" / "is incomplete" | partial copy | copy all three files from one export |
| `/ready` 503 "does not match sdlora.safety" | regexes edited in code or in `policy.json`, only one side | revert one side, or re-export and update the safety report if the change is intended |
| `/ready` 503 "rules hash to gate-…" | `metadata.json` from a different policy version | re-export; never hand-edit `model_version` |
| `/predict` 422 "send exactly one of `prompt` or `species`" | both or neither supplied | send exactly one |
| `/predict` 422 "unknown variant '…'; this artifact holds: …" | e.g. the reverted `lora_r16@1600` | use a listed variant or omit `variant` for the default |
| `/predict` 422 "species needs a `name` or a `scientific_name`" | taxonomy-only species object | add a name; the gate will not guess |
| `/predict` 422 `max_length` | prompt > 400 chars, or >8 prompts | trim / batch in 8s |
| everything is blocked | an over-broad new rule, or a client sending disallowed content | compare with `/model` metrics: red-team recall and the 1,000-caption FP rate should still be 1.000 / 0.0000 |
| latency jumps to tens of ms | CPU starvation (regexes are ~35 µs/prompt) | raise the CPU share |

## Reproduce the served numbers

```bash
python scripts/export_model.py --config configs/serve.yaml --verify-captions
cat artifacts/metrics.json
```

The export rebuilds `policy.json`/`metadata.json` from `configs/main.yaml` + `sdlora.safety`, runs all
60 red-team prompts through `GateService.plan`, copies the out-of-sample caption FP rate and the
un-served image-filter rates from `reports/kaggle_t4/main/results.json`, and (with `--verify-captions`)
re-derives the 1,000-caption FP rate from the pinned parquet. Rebuilds are byte-identical. If the model
card and `metrics.json` disagree after a re-export, the model card is stale; the artifact wins.
