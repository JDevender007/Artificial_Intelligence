# Runbook — PPE detection service (P03)

Stateless detector behind `ppedet.api`. One checkpoint, no database, no queue.

## Endpoints

| endpoint | answers | use |
|---|---|---|
| `GET /health` | 200 while the process lives, never touches the model | container liveness |
| `GET /ready` | 200 with the model version once the weights load; 503 with the reason otherwise | readiness probe |
| `GET /model` | class map, default confidence, weights SHA-256, training metrics, disclaimer | "which weights are live?" |
| `POST /predict` | `{"images": ["<base64>"], "conf": 0.25}` → detections + per-person compliance | scoring |

Every `/predict` response carries the disclaimer and `x-model-version`. That is deliberate: the
output is a review aid, and a caller that strips the field is doing so knowingly.

## Deploy

```bash
# 1. train (GPU; skip if you already have best.pt)
python scripts/run_experiment.py --config configs/ppe.yaml

# 2. package the weights (CPU, instant)
python scripts/export_model.py \
    --weights outputs/ppe/runs/pretrained_n_s0/weights/best.pt \
    --metrics reports/kaggle_t4/results.json

# 3. serve
docker compose up --build -d
curl -s localhost:8000/ready
```

The image is CPU-only and installs `libgomp1` (needed by torch) but not `libGL`
(`opencv-python-headless`).

## Smoke test

```bash
python - <<'PY'
import base64, io, json, urllib.request
from PIL import Image
buf = io.BytesIO(); Image.new("RGB", (640, 480), (90, 110, 90)).save(buf, format="PNG")
body = json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()], "conf": 0.25}).encode()
req = urllib.request.Request("http://localhost:8000/predict", body,
                             {"content-type": "application/json"})
print(json.dumps(json.loads(urllib.request.urlopen(req).read()), indent=2))
PY
```

A blank image returns zero detections and zero people — that is correct, not a failure. Use a
real site photo to see compliance rows. A 503 means the weights are missing; `docker compose logs
api` prints `weights not loaded` with the reason.

## Rollback

1. `docker compose down`
2. restore the previous `artifacts/model.pt` (and its `export.json`); `/model` reports
   `created_utc` and the weights SHA-256 so versions are identifiable
3. `docker compose up -d`
4. `curl /model` — confirm `created_utc` is the old one

## Monitoring

One JSON log line per request. Alert on:

| signal | field | alert when | why |
|---|---|---|---|
| errors | `status >= 500` | > 1% / 5 min | a 503 storm means the checkpoint is gone or unreadable |
| latency | `duration_ms` | p99 > 3 s | CPU inference at 640 px should be a few hundred ms; a jump means CPU starvation or a wrong imgsz |
| rejections | `status == 422` | > 2% / 5 min | upstream sends non-images, oversized photos, or a bad `conf` |
| flag rate | `non_compliant` in the `scored` event | > 3x the trailing daily rate | a wrong checkpoint, a changed camera angle, or a genuinely new site — all need a human look |

The `scored` event logs `people` and `non_compliant` counts, never images.

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, `no weights at` | nothing at `MODEL_WEIGHTS` | run the export step or mount the directory |
| `/ready` 503, `ultralytics is not installed` | the package was installed without its runtime deps | reinstall from `requirements-serve.txt` |
| `/predict` 422 `not valid base64` | client sent a data URL or double-encoded | strip `data:image/...;base64,` before sending |
| `/predict` 422 `longest side` | image over 4096 px | downscale client-side; the model runs at 640 px |
| `/predict` 422 `conf must be in (0, 1)` | `conf` outside the open interval | send 0.05–0.95 |
| Every person `unknown` | detections outside the expected item bands, or items not detected | inspect `/predict` `detections`; the rule is refusing to guess |
| `non_compliant` spikes | the no_* / presence confusion is firing | check against a manual review before acting; see the model card |

## What this service is not

A safety system. See [`MODEL_CARD.md`](../MODEL_CARD.md): small-object recall is 0.174 and the
absence classes are the weakest, both in the direction that misses violations.
