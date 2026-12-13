# Runbook — `openbook-qa` retrieval service

Endpoints, deployment, rollback, monitoring and failure modes for `ragqa.api`. The model card
([`MODEL_CARD.md`](../MODEL_CARD.md)) explains *what* the service answers and what it deliberately
does not; this file is about keeping it running.

## What runs

`uvicorn ragqa.api:app`, one process, CPU only. Startup loads the stack (`numpy`/`scipy`/`pandas`,
~2 s for the first import) and then reads `artifacts/` (1.47 MB of JSON: 2,038 chunks + config +
metadata + metrics) and builds the BM25 index in memory (~220 ms measured on this machine). There is
no database, no GPU, no external call at request time.

| endpoint | purpose | healthy answer |
|---|---|---|
| `GET /health` | liveness. Never touches the artifact, so a bad volume cannot fail it | 200 `{"status":"ok"}` |
| `GET /ready` | readiness. 503 with the reason until the artifact loads | 200 `{"status":"ready", ...}` |
| `GET /model` | chunker, threshold, artifact SHA-256, the measured metrics, dataset summary, versions | 200 |
| `POST /predict` | `{"questions": [..], "k": 5}` → quote or explained abstention | 200 |

`/health` and `/ready` are deliberately different: point the Kubernetes `livenessProbe` at `/health`
and the `readinessProbe` at `/ready`. If liveness depends on the artifact, a missing volume takes the
pod down and hides the real error.

## Deploy

```bash
python scripts/export_model.py --config configs/serve.yaml    # artifact (downloads SQuAD on the first run)
docker compose build                                          # image, torch-free (~250 MB)
docker compose up -d
curl localhost:8000/ready
```

The artifact is not in the image; `docker-compose.yml` mounts `./artifacts` read-only. In production
mount the same five files (`chunks.json`, `config.json`, `metadata.json`, `data_summary.json`,
`metrics.json`) from a volume, config map or object storage. They are written together by one export;
do not mix files from two exports — `config.json` and `chunks.json` are validated for consistency at
load (chunk ids, k_context, method), but a mismatched `metrics.json` would only misreport.

Environment:

| variable | default | meaning |
|---|---|---|
| `RAGQA_ARTIFACT` | `artifacts` | artifact directory |
| `LOG_LEVEL` | `INFO` | JSON log level |

## Configuration decisions

- `k` is the number of passages returned (1–20, default 5); the quote comes from one of them and the
  citation names which. Lower `k` means less evidence in the response, not a different answer.
- The abstention threshold (`standout_threshold`, currently **2.95**) is baked into `config.json` at
  export time, not configurable at runtime. That is deliberate: a runtime knob is how a threshold ends
  up tuned on production traffic with no record. To change it, change `configs/serve.yaml`, re-export,
  and the new `metrics.json` shows what it did to validation and test.

## Rollback

Two moving parts, either can be rolled back alone:

1. **Code:** redeploy the previous image tag. The image holds no state.
2. **Artifact:** point `RAGQA_ARTIFACT` at the previous directory (byte-copy of the five files) and
   restart. Nothing is migrated, so rollback is a directory swap.

Verify with `/ready` — `model_version` is `<git sha>-<artifact timestamp>`, so a stale artifact is
visible in one call. `x-model-version` on every response makes it possible to attribute a bad answer
to a specific artifact without reading logs.

## Monitoring

| signal | where | alert when |
|---|---|---|
| ready | `/ready` status | non-200 for 2 min (artifact gone or corrupt) |
| 5xx rate | proxy / structured logs (`status >= 500`) | >1% over 5 min |
| latency | log field `duration_ms` (p50/p95) | p95 > 100 ms (it is ~2.3 ms; a jump means paging or CPU contention) |
| abstain rate | log field `abstained` | >60% or <5% for an hour — the first means the corpus stopped matching, the second means the gate broke (the measured baseline is ~18–19% on test) |
| standout distribution | log field `standout` | mean shifts by >1σ from the deployed baseline: the traffic changed, or the corpus did |
| 422 rate | log field `status` | >5% — a client is sending bad `k`, empty questions or extra fields |

The service logs one JSON line per request with `request_id`, `method`, `path`, `status`,
`duration_ms`; `/predict` adds `n`, `abstained` and `standout`. It logs **no question text, passages
or answers** — keep it that way if you change the logging.

Not measured by the service: answer *quality*. `/predict` returns a quote and a citation; whether the
quote is the right sentence is the model-card number (F1 0.197, answer-in-quote 0.636), not a runtime
metric. To monitor drift in quality you need labelled traffic, not this process.

## Failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503 "no artifact at …" | volume not mounted / wrong `RAGQA_ARTIFACT` | fix the mount; `/health` stays 200, so the pod is not rescheduled into a crash loop |
| `/ready` 503 "missing chunks.json/config.json" | partial copy | copy all five files from one export |
| `/ready` 503 "incomplete chunks/config" | config edited by hand | re-export; `config.json` is generated |
| `/ready` 503 "only serves bm25" | artifact built for another retriever | rebuild with `configs/serve.yaml` (`method: bm25`) |
| `/predict` 422 "k must be in 1..20" | client asked for more passages than the contract | clamp client-side; 20 is the cap |
| `/predict` 422 "question is … characters" | question longer than 500 chars | truncate client-side |
| every request abstains | threshold too high for the corpus, or corpus not the expected one | compare `standout` in logs with the deployed baseline; re-export if the corpus changed |
| p95 latency jumps from ~2 ms to 100 ms+ | CPU throttling, or a container with 1 vCPU shared | raise the CPU limit; the index is in memory and query cost is linear in corpus size |
| startup OOM with a much larger corpus | BM25 holds a sparse matrix for every chunk | expected: this artifact is sized for 2,038 chunks; a 10× corpus needs a real index (see model card, "Future work") |

## Reproduce the served numbers

```bash
python scripts/export_model.py --config configs/serve.yaml
cat artifacts/metrics.json
```

The export re-measures everything through `RagService` — retrieval recall, the gate's coverage and
abstention rates, reader EM/F1 and the quote-contains-answer rate — and writes `artifacts/metrics.json`.
The committed report's retrieval row is copied into it for comparison. If a number in the model card
and a number in `metrics.json` disagree after a re-export, the model card is stale; the artifact wins.
