# Runbook — intent-routing service (P04)

Stateless classifier behind `textclf.api`. One artifact, no database.

## Endpoints

| endpoint | answers | use |
|---|---|---|
| `GET /health` | 200 while the process lives, never touches the model | container liveness |
| `GET /ready` | 200 with the model version once the artifact loads; 503 with the reason otherwise | readiness probe |
| `GET /model` | label list, threshold, metrics, dataset SHA-256, library versions | "which model is live?" |
| `POST /predict` | `{"texts": [...], "top_k": 3, "threshold": 0.78}` → intent, confidence, alternatives, `auto`/`human` | routing |

## Deploy

```bash
# 1. build the artifact (CPU; ~4 min, the C grid dominates)
python scripts/export_model.py --config configs/serve.yaml

# 2. serve
docker compose up --build -d
curl -s localhost:8000/ready
```

The artifact is built on the host because it reads `data/raw/*.csv`, which is gitignored. Mount
it read-only; `requirements-serve.txt` pins the same scikit-learn version the artifact was
pickled with, and `/ready` returns a `warnings` list if the live interpreter disagrees.

## Smoke test

```bash
curl -s localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"texts": ["my card was stolen yesterday"], "top_k": 3}' | python -m json.tool
```

Expected: 200, `intent` around `lost_or_stolen_card`, `route` either `auto` or `human`. A 503
means the artifact is missing — `docker compose logs api` prints `artifact not loaded` with the
reason.

## Rollback

1. `docker compose down`
2. restore the previous `artifacts/model.joblib` (and `metrics.json`); `/model` reports
   `created_utc` and the artifact SHA-256
3. `docker compose up -d`
4. `curl /model` — confirm `created_utc` is the old one
5. `/ready` prints a `warnings` list if the restored pickle was built with a different
   scikit-learn minor version; do not ignore it

## Monitoring

One JSON log line per request. Alert on:

| signal | field | alert when | why |
|---|---|---|---|
| errors | `status >= 500` | > 1% / 5 min | 503 = artifact gone or pickle incompatible |
| latency | `duration_ms` | p99 > 50 ms | TF-IDF + LR is single-digit ms; a jump means CPU starvation or an oversized batch |
| hand-off rate | `human` / `n` in the `routed` event | > 1.5x the trailing daily rate | the traffic moved away from the training distribution, or the artifact changed |
| label collapse | `intents` in the `routed` event | one intent > 40% of a day | an upstream formatter change, or a broken model |

`x-model-version` on every response attributes a shift to a specific artifact.

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, `no artifact at` | nothing at `MODEL_ARTIFACT` | run the export step or mount `./artifacts` |
| `/ready` 503, `cannot read` | truncated or incompatible pickle | rebuild with the pinned scikit-learn; the `warnings` list names the mismatch |
| `/ready` 503, `pipeline has N classes` | labels file and pipeline disagree | rebuild; do not hand-edit the bundle |
| `/predict` 422 `message is empty` | whitespace-only string | reject upstream |
| `/predict` 422 `the limit is 1000` | message over 1000 characters | truncate deliberately upstream, not silently here |
| Everything routes to `human` | threshold set too high, or confidence collapsed | check `/model` threshold; compare `confidence` distribution |
| Confidence looks over-confident | ECE is 0.063 by construction | expected; the threshold, not the probability, is the decision |

## What this service is not

The published headline model. The DistilBERT half of the blend is not in the repository; this
service is the linear baseline. See [`MODEL_CARD.md`](../MODEL_CARD.md).
