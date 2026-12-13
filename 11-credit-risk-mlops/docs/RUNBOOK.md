# Runbook — `credit-risk-mlops` scoring service

Endpoints, deployment, rollback, monitoring and failure modes for `credops.api`. The model card
([`MODEL_CARD.md`](../MODEL_CARD.md)) covers the model, the promotion gate and the ethics limits; this
file is about operating it.

## What runs

`uvicorn credops.api:app` (2 workers in the image via `WEB_CONCURRENCY=2`), CPU only. Startup loads
`models/model.joblib` + `models/metadata.json` (joblib/pickle — only ever load artifacts this pipeline
built, with the `requirements-serve.txt` pins) and checks the model's feature list against the API
schema. The model is **baked into the image at build time**; there is no runtime artifact mount in the
default Dockerfile. Application logs are one JSON object per line; predictions additionally go to a
JSONL log (inputs + probability + latency) that the drift monitor reads.

| endpoint | purpose | healthy answer |
|---|---|---|
| `GET /health` | liveness. Never touches the model, so a bad image/volume cannot fail it | 200 `{"status":"ok"}` |
| `GET /ready` | readiness. 503 with the reason until the model loads and its features match the schema | 200 `{"status":"ready","model_version":…}` |
| `GET /model`, `GET /model-info` | version, kind, threshold, test metrics, features, trained_at | 200 |
| `POST /predict` | one applicant row → probability + referral flag | 200 |
| `POST /predict/batch` | 1–1,000 rows → probabilities + flags | 200 |
| `GET /metrics` | Prometheus: request/row/flag counters, latency and probability histograms | 200 |

Point `livenessProbe` at `/health` and `readinessProbe` at `/ready`. Responses carry `x-request-id`
(echoed or generated) and `x-model-version` headers.

## Deploy

```bash
dvc repro                                       # or: python -m credops.pipeline train
docker build -t credops .                       # bakes models/ into the image
docker run -p 8000:8000 credops
curl localhost:8000/ready
```

CI (`p11-ci.yml`) trains a 1-seed smoke model, builds the image, smoke-tests it, then runs Locust
(20 users, 30 s) and records `docker stats`. The manual `p11-deploy.yml` retrains with `params.yaml`
and pushes a Hugging Face Docker Space (needs `HF_TOKEN` + `HF_SPACE` repo settings).

Environment:

| variable | default | meaning |
|---|---|---|
| `MODEL_DIR` | `models` | directory with `model.joblib` + `metadata.json` |
| `PREDICTION_LOG` | `logs/predictions.jsonl` | JSONL prediction log; empty string disables it |
| `LOG_LEVEL` | `INFO` | structured log level |
| `PORT` / `WEB_CONCURRENCY` | `8000` / `2` | image runtime (HF Spaces set `PORT`) |

Promotion path: a candidate becomes champion only through the gate in `params.yaml` (PR-AUC margin >
1 × seed std **and** ECE ≤ 0.03), is exported to `models/` and registered in MLflow as
`credit-default@champion`. No hand promotion.

## Rollback

The model is in the image, so rollback is an image rollback:

1. Redeploy the previous image tag (previous `model_version` in `/ready` confirms which is live).
2. Or, without rebuilding: point `MODEL_DIR` at a mounted directory holding the previous
   `model.joblib` + `metadata.json` pair and restart. The pairs must come from one export — the loaded
   `metadata.json` `features` are checked against the API schema at startup, and `model_version` in
   every response identifies what served each prediction.
3. MLflow keeps every registered version: `mlflow.sklearn.load_model("models:/credit-default@champion")`
   after re-pointing the alias is the supported way to fetch a prior champion back into `models/`.

## Monitoring

| signal | where | alert when |
|---|---|---|
| ready | `/ready` status | non-200 for 2 min (artifact missing, schema mismatch, or pickle/pin mismatch) |
| 5xx / latency | structured logs (`status`, `duration_ms`), `/metrics` histograms | p95 > 1 s sustained — the measured SLO is p95 740 ms at 20 users on one process, 490 ms in the 2-worker container |
| flag rate | `predict_flags_total` / rows | sudden step change: input distribution moved, or the threshold in a new export is wrong |
| score PSI | `credops.monitor` on `predictions.jsonl` (exit 1 on alert) | score PSI > 0.1 — the recession drill showed input PSI can stay silent while calibration collapses (ECE 0.142) |
| calibration (delayed) | matured cohorts, ~1 month lag | ECE on matured labels ≫ 0.03 gate value: recalibrate or roll back |
| 422 rate | logs (`status` 422) | >5%: clients sending protected attributes, out-of-range amounts, or >1,000-row batches |
| prediction log | disk usage of `PREDICTION_LOG` | growth unbounded: set retention/rotation; the log stores applicant inputs |

Not measured at runtime: true default outcomes (they mature a month late). The drift monitor's
input-PSI alert alone is *known* to miss concept shift — see the model card.

## Failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503 "model not loaded: FileNotFoundError …" | image built before `dvc repro`, or `MODEL_DIR` wrong | train/export first, rebuild the image (the artifact is baked in) |
| `/ready` 503 "features do not match the API schema" | `metadata.json` and `model.joblib` from different exports | restore the pair from one export; never mix |
| container exits on startup with pickle errors | serving pins drifted from training pins (the model is a pickle) | install exactly `requirements-serve.txt`; retrain if pins must move |
| `/predict` 422 | protected field sent (`SEX` etc. — rejected by design), out-of-range amount, missing field | send exactly the 19 schema fields within range |
| `/predict/batch` 422 | 0 or >1,000 rows | chunk to ≤1,000 |
| every response `flag=false` | threshold in `metadata.json` edited, or probabilities collapsed | compare `/model` threshold + test metrics with `reports/metrics.json`; roll back the image |
| p95 latency ≫ 740 ms local equivalent | CPU contention, or `WEB_CONCURRENCY=1` | raise workers/cores; batch rows if the caller pattern allows (no batching win measured — 50 rows ≈ 50 singles) |
| `docker build` fails at `COPY models/…` | no trained model on disk | run `dvc repro` (or the smoke train) before building |

## Reproduce the served numbers

```bash
python -m pytest -q                                                  # 18 tests, synthetic, no download
python -m credops.pipeline train --params configs/smoke.yaml         # 1-seed smoke train (CI path)
cat reports/metrics.json reports/drift.md                            # committed full-run numbers
locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 10 -t 30s
```

The full reported run (3 seeds, gate, drift drills, load test, cost) is `dvc repro` plus the Locust and
`docker stats` captures under `reports/`; the model card summarises them and the README carries the raw
tables. If the card and `reports/metrics.json` disagree, the reports win.
