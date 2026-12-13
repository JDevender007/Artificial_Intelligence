# Runbook — vision-from-scratch service (P02)

Stateless image classifier behind `dlfund.api`. One artifact, no database, no queue.

## Endpoints

| endpoint | answers | use |
|---|---|---|
| `GET /health` | 200 while the process lives, never touches the model | container liveness |
| `GET /ready` | 200 with the model version once the bundle loads; 503 with the reason otherwise | readiness probe |
| `GET /model` | architecture, dataset, classes, input size, checkpoint SHA-256, training metrics | "which weights are live?" |
| `POST /predict` | `{"images": ["<base64>"], "top_k": 3}` → ranked labels | scoring |

`/health` and `/ready` are deliberately different. If liveness also required the model, a
missing checkpoint would make the orchestrator kill and restart a healthy process forever.

## Deploy

```bash
# 1. train (GPU; skip if you already have a best.pt)
python scripts/run_experiment.py --config configs/cifar10.yaml

# 2. bundle the checkpoint (CPU, instant)
python scripts/export_model.py \
    --checkpoint outputs/cifar10/checkpoints/<run>/best.pt \
    --model cnn --dataset cifar10 --metrics outputs/cifar10/<run>.json

# 3. serve
docker compose up --build -d
curl -s localhost:8000/ready
```

## Smoke test

```bash
python - <<'PY'
import base64, io, json, urllib.request
from PIL import Image
buf = io.BytesIO(); Image.new("RGB", (32, 32), (120, 30, 200)).save(buf, format="PNG")
body = json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()], "top_k": 3}).encode()
req = urllib.request.Request("http://localhost:8000/predict", body,
                             {"content-type": "application/json"})
print(json.dumps(json.loads(urllib.request.urlopen(req).read()), indent=2))
PY
```

Expected: 200 and three ranked labels. A 503 means the bundle is missing — `docker compose logs
api` prints `artifact not loaded` with the reason.

## Rollback

1. `docker compose down`
2. restore the previous `artifacts/model.pt` (keep a copy per version; `/model` reports
   `created_utc` and the checkpoint SHA-256 so you can identify them)
3. `docker compose up -d`
4. `curl /model` — confirm `created_utc` is the old one

No traffic splitting: one process, one artifact, replaced by file swap.

## Monitoring

One JSON log line per request. Alert on:

| signal | field | alert when | why |
|---|---|---|---|
| errors | `status >= 500` | > 1% / 5 min | 503 storm = artifact gone or weights/shape mismatch |
| latency | `duration_ms` | p99 > 150 ms | a 1.1 M-param CNN on 32×32 should be single-digit ms on CPU; a jump means CPU starvation |
| payload rejections | `status == 422` | > 2% / 5 min | upstream is sending non-images or oversized payloads |
| label collapse | `labels` in the `scored` event | one label > 80% of predictions over an hour | a broken upload path or a feed of near-identical images; also the first sign of a wrong checkpoint |

`x-model-version` on every response names the weights, so a metric shift can be attributed to
a specific bundle.

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, `artifact not loaded` | no `model.pt` at `MODEL_ARTIFACT` | run the export step, or mount the directory |
| `/ready` 503, `weights do not match` | bundle config and state_dict disagree (e.g. MNIST weights labelled CIFAR-10) | re-export with the matching `--dataset`/`--model` |
| `/predict` 422 `not valid base64` | client double-encoded or sent a data URL (`data:image/png;base64,`) | strip the prefix before sending |
| `/predict` 422 `limit is 2000000` | image over 2 MB | downscale client-side; the model only sees 32×32 |
| Confident nonsense | random-weight bundle (tests) or out-of-domain photo | check `/model` metrics; CIFAR-10 is 32×32 thumbnails |

## What this service is not

It is a demonstration of the training pipeline, not a vision product. Ten classes, 32×32
inputs, no out-of-distribution handling, no demographic evaluation. See
[`MODEL_CARD.md`](../MODEL_CARD.md).
