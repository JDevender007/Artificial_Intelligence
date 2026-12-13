# Runbook — load-forecasting service (P05)

One endpoint that refits SARIMA per request. No checkpoint, no database, no queue.

## Endpoints

| endpoint | answers | use |
|---|---|---|
| `GET /health` | 200 while the process lives, never touches the model | container liveness (a forecast is slow, so a liveness probe must not forecast) |
| `GET /ready` | 200 with the model version once the artifact loads; 503 with the reason otherwise | readiness probe |
| `GET /model` | spec (window, horizon, orders), metrics (served subset + committed full test), dataset SHA-256 | "which model is live?" |
| `POST /predict` | `{"histories": [[...]], "horizon": 24}` → forecast, 80% interval, seasonal-naive reference | scoring |

## Deploy

```bash
# 1. build the artifact (reads the UCI zip, ~5 min: 30 SARIMA fits)
python scripts/export_model.py --config configs/serve.yaml

# 2. serve
docker compose up --build -d
curl -s localhost:8000/ready
```

## Smoke test

```bash
python - <<'PY'
import json, urllib.request
history = [1.0 + 0.6 * ((i % 24) / 24) for i in range(30 * 24)]   # 30 days, diurnal ramp
body = json.dumps({"histories": [history], "horizon": 24}).encode()
req = urllib.request.Request("http://localhost:8000/predict", body,
                             {"content-type": "application/json"})
out = json.loads(urllib.request.urlopen(req, timeout=30).read())
print(out["predictions"][0]["model"], out["predictions"][0]["forecast_kw"][:3])
print(out["predictions"][0]["interval_source"])
PY
```

Expected: 200 in about 2 s, 24 values, an interval for each. A 503 means the artifact is missing —
`docker compose logs api` prints `artifact not loaded` with the reason.

## Rollback

1. `docker compose down`
2. restore the previous `artifacts/model.joblib`; `/model` and `/ready` report `created_utc` and the
   artifact SHA-256
3. `docker compose up -d`
4. `curl /model` — confirm `spec.window_days` / `horizon` and `created_utc`

## Monitoring

One JSON log line per request. Alert on:

| signal | field | alert when | why |
|---|---|---|---|
| errors | `status >= 500` | > 1% / 10 min | 503 = artifact gone; 500 = statsmodels returned a non-finite forecast the fallback did not catch |
| latency | `duration_ms` | p99 > 6 s | a fit is ~2 s; a jump means CPU starvation or a much longer window |
| fallbacks | `fallback` in the `forecast` event | any true, sustained | the SARIMA fit failed and the answer is seasonal naive — correct, but not the model the metrics describe |
| input rejections | `status == 422` | > 2% / 10 min | clients sending short, negative or NaN histories |
| forecast level | `peak_kw` in the `forecast` event | > 2x the trailing same-hour median | a unit change upstream (W instead of kW) or a genuinely extreme day; both need a human |

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, `no artifact at` | nothing at `MODEL_ARTIFACT` | run the export step or mount `./artifacts` |
| `/ready` 503, `incomplete spec` | a hand-edited or truncated bundle | rebuild; do not patch the joblib |
| 422 `would silently zero-pad` | history shorter than `window_days` (28 days) | send at least 672 hourly values |
| 422 `at least 192 are required` | history under 8 days | same |
| 422 `negative load` | sensor artefact or sign convention flipped | clean upstream; this target is non-negative kW |
| `fallback_used: true` | SARIMA failed to fit that window | inspect the history for a flat/degenerate window; the naive answer is a safe degradation |
| Interval looks wide | January residual quantiles, empirical | expected; see the model card |

## What this service is not

A better model than the committed Transformer, and not a real-time controller. See
[`MODEL_CARD.md`](../MODEL_CARD.md) for the paired-bootstrap comparison that calls the difference
a tie at the day level.
