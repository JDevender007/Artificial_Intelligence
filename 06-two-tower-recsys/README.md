# MovieLens-1M retrieval: popularity vs BPR-MF vs a two-tower with a popularity prior, FAISS + FastAPI

![CI](https://github.com/JDevender007/Artificial_Intelligence/actions/workflows/p6-ci.yml/badge.svg)

This project recommends movies a user will like next. It compares three model families on a **time-based split**, so every model is scored on the future: a popularity baseline, BPR matrix factorisation and a two-tower model with user/item features and corrected negative sampling. Ablations show what each part of the two-tower is worth. The item vectors are served through a FAISS index behind a FastAPI service, which also handles brand-new users from a few liked movies.

**Headline result:** the two-tower **plus a popularity prior whose weight is chosen on the validation period** is the best model here on recall@20: **0.105 ± 0.002**, against 0.097 ± 0.002 for BPR-MF, 0.092 for popularity and 0.090 ± 0.002 for the same tower without the prior (paired-bootstrap CIs exclude 0 in all three comparisons). The prior is one scalar: `score + α · log1p(item count)`, with α picked per seed on the validation split and frozen before the test period is scored. It buys accuracy with catalogue coverage — 0.132 of the catalogue at k=20 against 0.361 for the plain tower — and that trade is reported, not hidden.

## Problem and success criteria

| | |
|---|---|
| Task | top-k recommendation from implicit feedback: rating ≥ 4 = "liked" |
| Primary metric | **recall@20** on the test period, averaged over users with at least one liked test item |
| Also reported | recall@10/50, NDCG@10/20, catalogue coverage@20, tail share@20 (share of recommendations outside the top-10% items), cold-item recall, recall by user-activity segment, FAISS recall vs exact search and latency |
| Ranking rule | every item the user rated before the cutoff (any rating) is removed from the ranking |
| Baselines | `popularity` (train positives, log-scaled) and `bpr_mf` (BPR matrix factorisation, dim 64) |
| Main model | `two_tower`: user tower = mean of the last 30 liked items + gender/age/occupation; item tower = genres + release decade (+ ID); in-batch and 256 random negatives, logQ correction, temperature 0.05 |
| Prior | `two_tower_pp`: the same network, scored as `cos + α · log1p(count)`, with α chosen on the validation period from 0.0 … 1.6 (α = 0.0 reproduces the plain model exactly) and the counts taken from the splits visible before each cutoff |
| Protocol | 3 seeds, mean ± std. Early stopping on val recall@20; the prior weight is chosen on val, never on test. Paired bootstrap over test users (1,000 resamples) for model differences. |

## Data

| | |
|---|---|
| Dataset | [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) (GroupLens), downloaded on the first run |
| Licence | **Research use only, no redistribution, no commercial use.** The repo contains no MovieLens data: `data/` and `outputs/` (including `serve/meta.json`, which holds titles and per-user history) are git-ignored. Cite Harper & Konstan (2015) when you publish results. |
| Size (computed) | 6,040 users, 3,883 movies, 1,000,209 ratings (density 4.3%), 575,281 positives |
| Split | **global temporal**: train = before 2000-12-02, val = up to 2000-12-29, test = after. Train 800,164 / val 100,024 / test 100,021 ratings. Test has 1,188 users with a liked item; 195 of them have no train ratings at all; 50 test positives are on movies with no train ratings. |
| Statistics | `data_summary.md` is computed by `movierec.data.summary`; no number here is typed in by hand. |

Why a global time split and not leave-last-out: a random or per-user split lets a model train on ratings made *after* the ones it is tested on, which inflates scores. The cost is a hard test set: it is small, and many test users are cold.

Privacy: ML-1M users are anonymous IDs with gender, age bucket, occupation and zip code. I do not use zip codes. Gender and age are used as features, so the error analysis checks segments; a real system would need a fairness review before using protected attributes.

## Approach

```mermaid
flowchart LR
    A[ml-1m.zip] --> B[parse + global time split<br/>train / val / test]
    B --> P[popularity]
    B --> M[BPR-MF<br/>uniform negatives]
    B --> T[two-tower<br/>history + features<br/>in-batch + random negs, logQ]
    T --> R[rerank<br/>score + α·log1p(count)<br/>α chosen on val]
    P & M & R --> E[eval: recall/NDCG@k<br/>segments, bootstrap,<br/>head/tail/cold hits]
    R --> X[item vectors + prior] --> F[FAISS flat / HNSW]
    F --> S[FastAPI<br/>/recommend/user_id<br/>/recommend/cold]
```

Trade-offs (one recommendation each):

- **BPR-MF as the learned baseline, not ALS:** it optimises a ranking loss directly with the same negative-sampling machinery as the two-tower, so the comparison isolates features and the loss correction.
- **Two-tower over pure MF for serving:** the user tower takes a history of item IDs and demographics, so it can score a brand-new user without retraining. MF can only fall back to popularity.
- **logQ correction on in-batch negatives:** popular items appear as negatives more often, so without the correction the model learns to push them down. The ablation below shows how big this effect is.
- **One scalar popularity prior instead of retuning the loss:** the no-logQ ablation says the loss is a popularity dial. Rather than tune the loss coefficient on the test period, the dial is applied at inference as `α · log1p(count)` and α is chosen on validation. One parameter, chosen out of sample, and α = 0.0 is exactly the plain model, so the comparison is honest.
- **HNSW with ef=32 for serving:** 0.991 recall vs exact search at less than half the flat-index latency. At 3,883 items a flat index is also fine; HNSW is there to show the trade-off.

## Repository structure

```
06-two-tower-recsys/
├── configs/            ml1m.yaml (full run), smoke.yaml (synthetic data, CI)
├── src/movierec/
│   ├── config.py       dataclass configs + validation, the prior grid
│   ├── data.py         download, parsing, features, temporal split, synthetic data for tests
│   ├── models.py       Popularity, BPR-MF, TwoTower (+ shared-history and prior variants), training loop
│   ├── metrics.py      top-k with exclusion, recall/NDCG, coverage, tail share, paired bootstrap
│   ├── index.py        numpy / FAISS flat / HNSW index + benchmark
│   ├── experiment.py   runs every model x seed (prior chosen on val), writes reports, exports serve/
│   └── service.py      FastAPI app (reranks with the exported prior when present)
├── scripts/            run_experiment.py, make_notebook.py, check_readme_numbers.py
├── notebooks/          kaggle_run.ipynb (thin wrapper)
├── reports/kaggle_t4/  the reports from the run below
├── tests/              23 tests on synthetic data (+1 FAISS test skipped without faiss)
└── docs/               INTERVIEW.md, DEMO_SCRIPT.md, CAREER.md
```

## Commands

```bash
uv venv --python 3.13 .venv && uv pip install -r requirements.txt -r requirements-dev.txt -e . --no-deps
pip install -r requirements-gpu.txt   # optional: faiss exact search; numpy is the fallback
python scripts/run_experiment.py --config configs/ml1m.yaml           # all models x 3 seeds, resumable
python scripts/run_experiment.py --config configs/smoke.yaml          # 1-minute synthetic run
python scripts/export_model.py --config configs/serve.yaml            # serving artifact + its own metrics (~90 s)
uvicorn movierec.service:app                                          # reads MOVIEREC_SERVE_DIR (default artifacts/serve)
pytest && ruff check . && python scripts/check_readme_numbers.py  # last one proves the tables above match reports/
```

```bash
python scripts/export_model.py --config configs/serve.yaml   # artifacts/serve/ + measured metrics (~90 s on CPU)
uvicorn movierec.service:app                                 # reads MOVIEREC_SERVE_DIR (default artifacts/serve)
```

```bash
curl "localhost:8000/recommend/1?k=10"
curl -X POST localhost:8000/recommend/cold -H "content-type: application/json" \
     -d '{"gender":"F","age":25,"occupation":3,"liked_movie_ids":[1,2355,3114],"k":10}'
```

## Serving

The API is in `movierec.service` and the ranking it calls is in `movierec.serving` (so the mechanics
are tested without HTTP). It serves **`two_tower_pp` seed 0** — the experiment's `serve_model` — from
a 13 MB artifact directory that `scripts/export_model.py` builds and scores itself:

| endpoint | answers |
|---|---|
| `GET /health` | 200 while the process lives; never touches the artifact, so a bad volume cannot fail liveness |
| `GET /ready` | 200 with the model version and checkpoint SHA-256 once loaded, 503 with the reason otherwise |
| `GET /model` | model, prior weight, index kind, the measured metrics, dataset summary, library versions |
| `GET /recommend/{user_id}?k=10` | top-k for a MovieLens user with a precomputed vector (1 ms/user) |
| `POST /recommend/cold` | `{gender, age, occupation, liked_movie_ids, k}` → user tower on the fly, top-k |

Three things worth knowing:

- **The served artifact is measured, not assumed.** The export trains seed 0 with the committed
  config, then ranks every test user *through the serving class* and writes `metrics.json`. On this
  machine that gave recall@10 0.0614, recall@20 0.1000, NDCG@20 0.2086 — against the committed
  seed-0 row (0.0638 / 0.1070 / 0.2198) and the 3-seed headline (0.062 ± 0.004 / 0.105 ± 0.002).
  The rebuild is slightly weaker: `set_seed` fixes the initialisation, but cuDNN kernels are not
  bit-reproducible across devices, so early stopping fired at epoch 1 instead of 2 and the
  validation-chosen prior weight was 0.05 instead of 0.1. The card reports both; **no published
  headline changed**.
- **No confidence threshold, deliberately.** The scores are inner products between learned vectors,
  not calibrated probabilities, and a cold user's scale differs from a warm one's. A cut-off would be
  an unvalidated number, so the API returns top-k and rejects what it cannot answer (unknown user
  404, bad age/occupation 422, `k` outside 1–100 422).
- **The prior is exported, not recomputed.** `two_tower_pp` reranks with
  `score + α·log1p(item count)`; the artifact carries α and the counts so the API reproduces the
  ranking the report scored rather than a lookalike.

Operating notes: [`docs/RUNBOOK.md`](docs/RUNBOOK.md). Served-vs-committed numbers, the cold-item
limitation and the ethics of serving demographic features: [`MODEL_CARD.md`](MODEL_CARD.md).

The results below come from a Kaggle run (`notebooks/kaggle_run.ipynb`, Tesla T4, torch 2.11.0+cu130, faiss 1.16.0, numpy 2.1.3, scipy 1.16.3, fastapi 0.141.1). The pins in `requirements.txt` are the versions in my local env; the Kaggle image versions differ slightly and are listed in [`reports/kaggle_t4/env.txt`](reports/kaggle_t4/env.txt).

## Results

Test period, 1,188 users, mean ± std over seeds 0, 1, 2. Raw tables: [`reports/kaggle_t4/`](reports/kaggle_t4/).

| model | recall@10 | recall@20 | recall@50 | NDCG@10 | NDCG@20 | coverage@20 | tail share@20 |
|---|---|---|---|---|---|---|---|
| popularity | 0.057 ± 0.000 | 0.092 ± 0.000 | 0.181 ± 0.000 | 0.217 ± 0.000 | 0.204 ± 0.000 | 0.058 ± 0.000 | 0.000 ± 0.000 |
| bpr_mf | 0.057 ± 0.002 | 0.097 ± 0.002 | 0.191 ± 0.002 | 0.209 ± 0.013 | 0.200 ± 0.010 | 0.257 ± 0.110 | 0.123 ± 0.096 |
| two_tower | 0.053 ± 0.002 | 0.090 ± 0.002 | 0.171 ± 0.001 | 0.177 ± 0.001 | 0.172 ± 0.001 | 0.361 ± 0.038 | 0.251 ± 0.027 |
| **two_tower_pp** | **0.062 ± 0.004** | **0.105 ± 0.002** | **0.202 ± 0.001** | **0.222 ± 0.010** | **0.213 ± 0.007** | 0.132 ± 0.029 | 0.015 ± 0.014 |
| two_tower_shared | 0.054 ± 0.002 | 0.088 ± 0.004 | 0.170 ± 0.004 | 0.183 ± 0.007 | 0.173 ± 0.004 | 0.346 ± 0.069 | 0.236 ± 0.076 |
| two_tower, no features | 0.044 ± 0.002 | 0.077 ± 0.003 | 0.156 ± 0.005 | 0.156 ± 0.006 | 0.152 ± 0.005 | 0.336 ± 0.060 | 0.241 ± 0.052 |
| two_tower, no logQ | 0.024 ± 0.001 | 0.044 ± 0.003 | 0.088 ± 0.004 | 0.083 ± 0.003 | 0.082 ± 0.004 | **0.558 ± 0.095** | **0.724 ± 0.031** |
| two_tower, in-batch negs only | 0.051 ± 0.001 | 0.086 ± 0.004 | 0.168 ± 0.007 | 0.181 ± 0.006 | 0.173 ± 0.003 | 0.336 ± 0.060 | 0.230 ± 0.065 |

Cold-item recall@20 is 0.020 ± 0.020 for the plain tower and no-logQ, 0.013 for in-batch-only and 0.000 for the prior, shared-history and no-features variants: 50 test positives on unseen movies are too few to learn from. Training time per seed on the T4: BPR-MF 9 s, two-tower 27 s, with the prior 27 s (the prior costs only its 9-point validation sweep), shared history 42 s.

Paired bootstrap over users, recall@20 difference (A − B):

| A | B | diff | 95% CI | share ≤ 0 |
|---|---|---|---|---|
| two_tower | popularity | −0.0025 | [−0.0097, +0.0056] | 0.737 |
| two_tower | bpr_mf | **−0.0076** | [−0.0138, −0.0014] | 0.991 |
| bpr_mf | popularity | +0.0051 | [+0.0001, +0.0104] | 0.024 |
| two_tower | no features | **+0.0129** | [+0.0091, +0.0171] | 0.000 |
| two_tower | no logQ | **+0.0459** | [+0.0405, +0.0516] | 0.000 |
| two_tower | in-batch only | +0.0035 | [+0.0001, +0.0069] | 0.021 |
| **two_tower_pp** | popularity | **+0.0131** | [+0.0084, +0.0186] | 0.000 |
| **two_tower_pp** | bpr_mf | **+0.0081** | [+0.0034, +0.0129] | 0.000 |
| **two_tower_pp** | two_tower | **+0.0157** | [+0.0108, +0.0205] | 0.000 |
| two_tower_shared | popularity | −0.0044 | [−0.0113, +0.0031] | 0.881 |
| two_tower_shared | bpr_mf | **−0.0095** | [−0.0152, −0.0035] | 0.998 |
| two_tower_shared | two_tower | −0.0019 | [−0.0055, +0.0015] | 0.842 |

What this says:

- **The prior turns the losing model into the best one.** +0.0157 over the identical network with α = 0 (CI [+0.0108, +0.0205]) and +0.0081 over BPR-MF (CI [+0.0034, +0.0129]). It is one scalar per seed (α = 0.1, 0.05, 0.1), picked on validation where the curve is smooth and peaked, not at a grid edge.
- **The plain two-tower still loses to BPR-MF** (CI fully below 0) and is not distinguishable from popularity. That result stands and the row stays in the table.
- **A shared item encoder for the history does not help:** 0.088 vs 0.090, CI [−0.0055, +0.0015]. It stays as an ablation, not a headline.
- **logQ correction is still the biggest single factor:** without it, recall@20 falls to 0.044 and 72% of recommendations come from the tail. **Side features** are worth +0.013 with a CI that excludes 0. **Random negatives on top of in-batch negatives** add +0.0035, at the edge of significance.
- **The gain is bought with coverage.** `two_tower_pp` covers 13% of the catalogue at k=20 against 36% for the plain tower, and 1.5% of its recommendations are tail items against 25%. Ranking head items well is what this metric rewards (47% of liked test pairs are on the top-10% items), so the prior is a legitimate fix for the metric and a questionable one for discovery.

Recall@20 by number of ratings before the test period (train + val, any rating value; mean over seeds):

| segment | users | popularity | bpr_mf | two_tower | two_tower_pp | two_tower_shared |
|---|---|---|---|---|---|---|
| 0 ratings before test | 29 | 0.128 | 0.128 | 0.098 | 0.126 | 0.113 |
| 1-19 | 99 | 0.107 | 0.102 | 0.120 | **0.126** | 0.116 |
| 20-99 | 338 | 0.095 | 0.104 | 0.105 | **0.119** | 0.107 |
| 100-299 | 413 | 0.088 | 0.094 | 0.084 | **0.099** | 0.082 |
| 300+ | 309 | 0.087 | 0.090 | 0.070 | **0.091** | 0.064 |
| no *train* ratings (MF falls back to popularity) | 195 | 0.105 | 0.105 | 0.100 | **0.118** | 0.102 |

The prior model is first or tied-first in every segment, including the heavy users (300+ ratings before test) where the plain tower lost 0.020 to BPR-MF — the prior repairs exactly that segment, because heavy users' next likes overlap most with popular items. For cold users it keeps most of the tower's advantage over BPR-MF (0.118 vs 0.105), since BPR can only fall back to the popularity list there.

**Retrieval index** (two_tower_pp seed 0, 3,883 items, dim 64, 1,188 queries, k=20, one query at a time on the Kaggle CPU):

| index | recall vs exact | p50 ms | p95 ms | build s |
|---|---|---|---|---|
| numpy brute force | 1.0000 | 0.1234 | 0.1685 | 0.0000 |
| FAISS flat | 1.0000 | 0.0689 | 0.1590 | 0.0003 |
| HNSW ef=16 | 0.9456 | 0.0219 | 0.0332 | 0.3994 |
| HNSW ef=32 | 0.9906 | 0.0300 | 0.0435 | 0.4001 |
| HNSW ef=64 | 0.9991 | 0.0386 | 0.0576 | 0.3979 |
| HNSW ef=128 | 0.9999 | 0.0626 | 0.0872 | 0.4028 |

At this catalogue size, search time is negligible next to the user-tower forward pass and HTTP overhead. HNSW matters only at 10⁵-10⁶ items. The prior is a rerank over a wider candidate pool, so serving it costs one extra vector read per candidate, not a second index.

## Error analysis

Seed 0, k=20 (tables: [`reports/kaggle_t4/error_analysis.md`](reports/kaggle_t4/error_analysis.md); the per-user example section is left out of the committed copy). I split the test hits by item popularity:

| model | head-item hit rate (25,607 pairs) | tail-item hit rate (28,795) | cold-item (50) |
|---|---|---|---|
| popularity | 0.161 | 0.000 | 0.000 |
| bpr_mf | 0.157 | 0.005 | 0.000 |
| two_tower | 0.119 | 0.014 | **0.040** |
| **two_tower_pp** | **0.172** | 0.000 | 0.000 |
| two_tower, shared history | 0.113 | 0.015 | 0.000 |
| two_tower, no features | 0.113 | 0.009 | 0.000 |
| two_tower, no logQ | 0.032 | **0.026** | 0.020 |
| two_tower, in-batch negs only | 0.128 | 0.009 | 0.020 |

- **The prior beats popularity at its own game.** It finds 17.2% of head-item pairs, against 16.1% for the popularity list and 11.9% for the plain tower. That is why recall@20 rises: the test period rewards head retrieval, and the prior is a smooth version of the popularity list that still respects the user vector.
- **It gives up the tail entirely.** The plain tower's 0.014 tail hit rate goes to 0.000 and its 0.040 cold-item hit rate to 0.000. Those are the model's actual discovery behaviour, and the prior trades them away. A product that values discovery should use a smaller α — the validation curve rises to a peak at α ≈ 0.05-0.1 and falls after, so the dial is inspectable rather than on/off.
- **logQ is a popularity dial too.** Without it the model hits the tail twice as often and the head five times less often. A partial correction is equivalent to a smaller prior; I now have both ends of that spectrum measured.
- **Cold users:** for the 195 users with no train ratings, the prior model scores 0.118 vs popularity's 0.105, using demographics plus whatever they liked in val.

## Limitations

- **One split, one dataset.** ML-1M is from 2000-2003. The test period is small (1,188 users) and dominated by a few heavy raters. The ± values cover seeds, not the split; the bootstrap covers the user sample.
- **The prior's weight is one number chosen on 1,103 validation users** and reused for the test period. It was stable across seeds (0.05-0.1) and the validation curve peaks inside the grid, but a different split could favour a different α, and I did not test an ensemble of α values.
- **Everything else in the two-tower is untuned.** Temperature, history length and negative counts are fixed at sensible defaults, so the row is this configuration, not two-tower models in general.
- **The accuracy win is metric-specific.** It comes with 13% coverage and essentially no tail retrieval. Without a diversity-aware objective or an online experiment, the honest reading is "best recall@k on this split", not "best recommender".
- **Offline metrics only.** Recall@k on held-out ratings is not the same as clicks; a model that recommends more tail items can look worse offline and still be better for users.
- **The API serves `two_tower_pp`:** seed-0 vectors, the FAISS index and the validation-selected prior, so the served ranking is the one scored above. On accuracy alone BPR-MF is no longer the pick for known users; on diversity it still is.

## Licences and ethics

- MovieLens-1M: GroupLens research licence. No redistribution, no commercial use, citation required. No ratings, user records or per-user histories are committed. This README names a handful of film titles to illustrate two example users.
- Using gender and age as features can reinforce stereotypes (for example "children's films for under-18s"). Before production I would compare recommendations across gender/age groups and drop the features if they do not improve quality for every group.
- Popularity feedback loops: a system trained on its own recommendations narrows the catalogue, and the prior makes it narrower by design. The coverage and tail-share columns exist so that this is monitored, not just accuracy.
- Code: MIT. FAISS: MIT. PyTorch: BSD-3.
