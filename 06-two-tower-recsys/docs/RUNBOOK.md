# Runbook — movierec service (P06)

One process, two read paths over a 13 MB artifact on local disk. No database, no queue, no GPU.

## Endpoints

| endpoint | answers | use |
|---|---|---|
| `GET /health` | 200 while the process lives, never touches the artifact | container liveness (a missing volume must not kill liveness — that is readiness) |
| `GET /ready` | 200 with the model version and checkpoint SHA-256 once loaded; 503 with the reason otherwise | readiness probe, deploy verification |
| `GET /model` | model, prior weight, index kind, measured metrics, dataset summary, versions | "which artifact is live, and what was it measured at?" |
| `GET /recommend/{user_id}?k=10` | top-k for a MovieLens user with a precomputed vector | warm path |
| `POST /recommend/cold` | `{gender, age, occupation, liked_movie_ids, k}` → top-k for a new user | cold path |

Errors are deliberate: unknown user → 404 (use `/recommend/cold`), bad age/occupation/`k` → 422,
artifact unavailable → 503. Scores are inner products and are only comparable within one response.

## Deploy

```bash
# 1. artifact: downloads MovieLens-1M if data/ is empty, trains + measures (~90 s on CPU, ~10 s on GPU)
python scripts/export_model.py --config configs/serve.yaml

# 2. serve
docker compose up --build -d
curl -s localhost:8000/ready | python -m json.tool
```

`/ready` must show `"status": "ready"` and a `checkpoint_sha256` that matches
`sha256sum artifacts/serve/two_tower.pt`. The image mounts the artifact read-only, so a rollback is a
file swap plus a restart.

## Smoke test

```bash
python - <<'PY'
import json, urllib.request
r = json.loads(urllib.request.urlopen("http://localhost:8000/ready").read())
print("ready:", r["model_version"], r["items"], "items, index", r["index"])
rec = json.loads(urllib.request.urlopen("http://localhost:8000/recommend/1?k=5").read())
print([(i["title"][:40], round(i["score"], 3)) for i in rec["items"]])
body = json.dumps({"gender": "F", "age": 25, "occupation": 3,
                   "liked_movie_ids": [1, 260, 1196], "k": 5}).encode()
req = urllib.request.Request("http://localhost:8000/recommend/cold", body, {"content-type": "application/json"})
print([i["title"][:40] for i in json.loads(urllib.request.urlopen(req).read())["items"]])
PY
```

Expected: five titles and descending scores; the cold call returns five different titles. A 503 means
the artifact is not mounted — `docker compose logs api` prints `artifact not loaded` with the reason.

## Rollback

1. `docker compose down`
2. restore the previous `artifacts/serve/` (the five files travel together — checkpoint, item
   vectors, user vectors, prior, meta)
3. `docker compose up -d`
4. `curl /ready` — confirm the `checkpoint_sha256` is the one you restored, and `curl /model` for
   `metrics.serving`

Never mix files from two exports: `user_vecs.npy` row order and `prior.json` are both tied to the
`item_raw`/`user_raw` lists in that artifact's `meta.json`.

## Monitoring

One JSON line per request. Alert on:

| signal | field | alert when | why |
|---|---|---|---|
| errors | `status >= 500` | > 1% / 10 min | 503 = artifact gone or unreadable; 500 = a bug in the ranking path |
| readiness flapping | `/ready` non-200 | 2 consecutive probes | file mount lost or artifact truncated |
| latency | `duration_ms` | p99 > 50 ms | one dot product over 3,883 items is ~1 ms; a jump means the NumPy fallback is doing something unexpected or the host is starved |
| unknown users | `status == 404` | > 10% / 10 min | clients are sending ids outside the 6,040 MovieLens users; the cold endpoint is the right one |
| repeated top item | `top` in the `recommend` event | one id > 50% of traffic | a broken user vector or a wrong prior file — the measured coverage@20 is 12.7%, not one film |
| cold traffic | path `/recommend/cold` | > 50% of requests | cold users are the weakest path (no evaluation as a condition); investigate before trusting the output |

## Known failure modes

| symptom | cause | fix |
|---|---|---|
| `/ready` 503, `no exported artifact at` | nothing at `MOVIEREC_SERVE_DIR` | run the export, mount `./artifacts/serve` |
| `/ready` 503, `meta.json is missing or unreadable` | partial copy | re-copy all five files, not a subset |
| `/ready` 503, `prior.json has N items` | prior from another export | rebuild the whole directory |
| `/ready` 503, `two_tower.pt cannot be loaded` | torch version mismatch or truncated save | rebuild inside the image's torch version (`torch.load` is not portable across majors) |
| 404 on a user you expect | the id is not a MovieLens user id | use `/recommend/cold` with features + liked movies |
| 422 `age must be one of` | age sent as a number, not a MovieLens band | send one of `[1, 18, 25, 35, 45, 50, 56]` |
| 422 `extra_forbidden` | unknown field in the JSON body | the schema is strict on purpose; drop the field |
| scores all negative | inner products are unnormalised | expected; only the ordering is meaningful |

## What this service is not

A production ranker: recall@20 is 0.10 and the card says the differences from the baselines are what
the report claims, not that the model is good. The served rebuild is one seed and is slightly weaker
than the committed mean; see `MODEL_CARD.md`.
