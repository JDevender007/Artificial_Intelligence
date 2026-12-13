# Runbook — credit-default service (P01)

Operational notes for `credit_default.api`. The service is stateless: it loads one artifact
at start-up and answers `/predict`. Nothing else needs a database, a queue or a cache.

## Endpoints and what each one is for

| endpoint | status it answers | use |
|---|---|---|
| `GET /health` | always 200 while the process lives | container liveness probe. It does **not** touch the model, so a container that cannot load its artifact is reported unhealthy rather than restart-looped by an orchestrator |
| `GET /ready` | 200 when the artifact is loaded, 503 with the reason otherwise | load-balancer readiness. Do not send traffic before this is 200 |
| `GET /model` | 200 with the artifact's provenance and measured metrics | "which model is live, and what was it measured at?" |
| `POST /predict` | 200 / 422 / 503 | scoring. 422 is a client bug (bad row), 503 is us (no artifact) |

`/health` and `/ready` are different on purpose. Collapsing them is the classic way to get a
restart loop when the artifact is missing, because the orchestrator sees "unhealthy" and
kills a process that was working fine.

## Deploy

```bash
# 1. build the artifact in the pinned environment (first time, or after a code change)
docker compose run --rm api python scripts/export_model.py

# 2. start
docker compose up --build -d

# 3. verify
curl -s localhost:8000/health
curl -s localhost:8000/ready
curl -s localhost:8000/model | head -20
```

The first export downloads the UCI file (~5 MB) into `./data/raw`; after that it is offline.

## Smoke test

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "records": [{
    "LIMIT_BAL": 20000, "PAY_1": 2, "PAY_2": 2, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 15000, "BILL_AMT2": 14000, "BILL_AMT3": 0, "BILL_AMT4": 0, "BILL_AMT5": 0,
    "BILL_AMT6": 0, "PAY_AMT1": 1000, "PAY_AMT2": 1000, "PAY_AMT3": 0, "PAY_AMT4": 0,
    "PAY_AMT5": 0, "PAY_AMT6": 0
  }]
}'
```

Expected: 200, one entry, `decision` either `approve` or `review`, plus the threshold and
model version. A 500 here is a bug; a 503 means the artifact is missing — check `docker
compose logs api` for `artifact not loaded`.

## Rollback

The artifact is a single file and the image is tagged locally:

1. `docker compose down`
2. restore the previous `artifacts/model.joblib` (keep the last known-good copy outside the
   repo, e.g. `artifacts/archive/model-<utc>.joblib`; the export prints its version)
3. `docker compose up -d`
4. `curl /model` — confirm `model_version` and `created_utc` are the old ones

There is no blue/green traffic split: this is one process, and a wrong model is corrected by
replacing the file. If a bad model ever needs to be served alongside a good one, that is a new
piece of work, not a config flag.

## Monitoring

There is no Prometheus endpoint by design (no extra dependency in the hot path). Every
request emits one JSON line; ship stdout and alert on these four signals:

| signal | field | alert when | why |
|---|---|---|---|
| error rate | `status >= 500` | > 1% over 5 min | a 503 storm usually means the artifact vanished or failed to unpickle |
| latency | `duration_ms` | p99 > 250 ms | a single LightGBM model plus preprocessing should stay in the low milliseconds; a jump means the container is starving for CPU |
| review rate | `reviews / n` | outside 10–35% for a day | the population or the model has moved. The threshold was fitted at ~20% |
| input rejection | `status == 422` | > 2% over 5 min | an upstream integration is sending malformed or protected fields |

`model_version` is on every response header (`x-model-version`) and in `/model`, so a metric
change can be attributed to a specific artifact. `x-request-id` is echoed if supplied, which
lets you join a client report to a log line.

## Drift and retraining

Watch `PAY_1` (the strongest single feature, AUC 0.693) and `LIMIT_BAL`. If their
distributions move, re-run `scripts/export_model.py` on fresh data — but note the honest
caveat: the training set is from 2005, so *any* current traffic is out of distribution, and
a refit on the same data does not fix that.

Retraining is manual and reviewed. The export is deterministic given the config, dataset
SHA-256 and library versions, all of which are recorded in the artifact.

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, log `artifact not loaded` | no file at `MODEL_ARTIFACT` | run the export, or fix the path |
| `/ready` 503, log mentions unpickling | artifact built with a different scikit-learn minor | rebuild inside the image; `load_artifact` logs a version warning when this is the case |
| `/predict` 422 `unknown field` | a client sent SEX/EDUCATION/MARRIAGE/AGE | intended: the API refuses protected attributes |
| `/predict` 503 | artifact unloaded | same as above; `/health` staying 200 is expected |
| import error `libgomp` | image built without `libgomp1` | use the provided Dockerfile |

## Limits worth restating

The bias audit finds a 0.384 TPR gap across education groups on the test set. This service is
a demonstration; it is not fit for real credit decisions, and no operational control in this
runbook changes that.
