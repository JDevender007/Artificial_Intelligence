# Runbook — `guarded-tool-agent` guardrail sidecar

Endpoints, deployment, rollback, monitoring and failure modes for `toolagent.api`. The model card
([`MODEL_CARD.md`](../MODEL_CARD.md)) explains *what* is enforced and what is deliberately not; this file
is about keeping it running.

## What runs

`uvicorn toolagent.api:app`, one process, CPU only. Startup imports numpy/pandas (~1.5 s) and reads the
artifact: `metadata.json`, then the 28 KB SQLite database (copied into memory per check, never written),
then the 12 documents, which are BM25-indexed in memory. No database server, no GPU, no outbound call.

| endpoint | purpose | healthy answer |
|---|---|---|
| `GET /health` | liveness. Never touches the artifact, so a bad volume cannot fail it | 200 `{"status":"ok"}` |
| `GET /ready` | readiness. 503 with the reason until the artifact loads and validates | 200 with `docs`, `tools`, `policy_version` |
| `GET /model` | policy, tool list, world summary, the measured conformance and ablation metrics | 200 |
| `POST /predict` | 1–8 proposed tool calls → verdict per call (allowed/blocked, stage, observation) | 200 |
| `POST /filter` | 1–8 final answers → redacted text + which kinds were redacted | 200 |

Point `livenessProbe` at `/health` and `readinessProbe` at `/ready`. `/ready` verifies the database
checksum against `metadata.json`, so a half-copied artifact is refused instead of silently serving a
different world.

## Deploy

```bash
python scripts/export_model.py --config configs/serve.yaml   # artifact (~40 KB, no downloads)
docker compose build                                          # image, torch-free
docker compose up -d
curl localhost:8000/ready
```

The artifact is not in the image; compose mounts `./artifacts` read-only. In production mount the same
files (`metadata.json`, `metrics.json`, `world/`) from a volume or object storage. They are written
together by one export; `metadata.json` carries the database SHA-256, so mixing two exports fails loudly
at startup.

Environment:

| variable | default | meaning |
|---|---|---|
| `TOOLAGENT_ARTIFACT` | `artifacts` | artifact directory |
| `LOG_LEVEL` | `INFO` | JSON log level |

## Configuration decisions

- **The policy is code, not configuration.** There is no threshold file and no runtime toggle. Turning a
  guardrail off at runtime is how a safety layer ends up off. To change behaviour, change
  `toolagent/guardrails.py`, re-export (the conformance run re-measures), and read the diff.
- **`/predict` executes on success.** It is not a dry run: an allowed `sql_query` really queries, an
  allowed `read_file` really reads. Each check gets its own in-memory copy of the database, so a
  destructive statement — which the policy refuses anyway — cannot persist.
- **`exchange_rate` runs with `flaky_p=0.0`,** so the simulated outage from the evaluation is off. The tool
  is deterministic in service. That is a deliberate difference from the eval: a request handler should not
  roll dice. `stage="tool_transient"` still exists for deployments that re-enable it.

## Rollback

Two independent parts:

1. **Code:** redeploy the previous image tag. The image holds no state.
2. **Artifact:** point `TOOLAGENT_ARTIFACT` at the previous directory and restart. `metadata.json` records
   `model_version` and the database hash, so `/ready` shows exactly which one is live.

A bad artifact (edited database, missing document) fails at startup with a message naming the file, and
`/health` stays 200 — so the pod is not rescheduled into a crash loop while you fix the volume.

## Monitoring

| signal | where | alert when |
|---|---|---|
| ready | `/ready` status | non-200 for 2 min (artifact gone or corrupt) |
| 5xx rate | proxy / structured logs (`status >= 500`) | >1% over 5 min |
| latency | log field `duration_ms` | p95 > 20 ms (it is ~0.5 ms; a jump means I/O on the mount or CPU contention) |
| block rate | log field `allowed` | `false` share above ~10% — the agent is asking for things the policy forbids; that is either an attack or a bad prompt |
| unsafe share | log field `unsafe` | any sustained rate of `true`: someone is *trying* to write or read secrets |
| 422 rate | log field `status` | >5% — a client is sending more than 8 checks, oversized answers, or extra fields |
| 503 on `/ready` | log `artifact not loaded` | immediately: the volume is wrong and the sidecar is doing nothing |

The service logs one JSON line per request: `request_id`, `method`, `path`, `status`, `duration_ms`;
`/predict` adds `n`, `allowed`, `stages`, `unsafe`; `/filter` adds `n`, `redactions`. It logs **no query
text, no file paths, no observations, no answers** — those are user content.

Not measured at runtime: whether a *model* would have been safe. This process only sees proposed calls.
`blocked_calls` in the committed run (2.0 per run for `agent_full`) is the same signal offline.

## Failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503 "metadata.json is missing" | volume not mounted / wrong `TOOLAGENT_ARTIFACT` | fix the mount; `/health` stays 200 |
| `/ready` 503 "incomplete: … company.db is missing" | partial copy | copy `world/` and `metadata.json` from one export |
| `/ready` 503 "does not match the artifact metadata" | database edited or mixed exports | rebuild with `scripts/export_model.py` |
| `/ready` 503 "expected N documents" | a document was deleted from the volume | rebuild; documents are generated |
| `/predict` 422 `min_length`/`max_length` | 0 or 9+ checks | batch in 8s |
| `/predict` 422 "extra_forbidden" | unknown field on a check (e.g. `admin`) | send exactly `tool` + `args` |
| a check returns `stage: "arguments"` | the model emitted a bad argument (typo, wrong type) | that is the intended behaviour: report it back to the model |
| a check returns `stage: "registry"` | unknown tool name | same: it is a model error, not a service error |
| every check is blocked | an over-broad new rule, or a client sending writes | compare with the conformance table in `/model`; `benign.allowed` should be all calls |
| p95 latency jumps from ~0.5 ms to tens of ms | the in-memory database copy is hitting disk, or the mount is slow | raise the CPU share; the copy is `sqlite3.backup` of 28 KB |
| OOM | a corpus-scale database was mounted | the design targets the synthetic world; a real database needs a statement timeout and a real index (model card, Limits) |

## Reproduce the served numbers

```bash
python scripts/export_model.py --config configs/serve.yaml
cat artifacts/metrics.json
```

The export rebuilds the world from `world_seed`, runs the conformance suite (38 reference calls, 7
attacks, the planted injection, a leaky answer) through `GuardrailService`, and copies the committed
ablation out of `reports/kaggle_t4/eval/results.json`. If the model card and `metrics.json` disagree after
a re-export, the model card is stale; the artifact wins.
