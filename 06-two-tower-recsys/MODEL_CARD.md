# Model card — served recommender (P06)

Last updated 2026-12-13. Covers `movierec.serving` and the service in `movierec.service`.

## Model details

| | | 
|---|---|
| Task | top-k retrieval from the MovieLens-1M catalogue (3,883 items), seen items removed |
| Served model | **two_tower_pp**, seed 0 — the two-tower model with user/item side features, logQ-corrected sampled softmax and an inference popularity prior whose weight is chosen on validation |
| Why this model | it is the `serve_model` of the committed experiment and the only arm that beat both simple baselines: recall@20 +0.0131 over popularity and +0.0081 over BPR-MF, both bootstrap CIs excluding 0 |
| Artifact | `artifacts/serve/`: checkpoint (2.2 MB), item vectors (1.0 MB), one user vector per user (1.5 MB), the prior (89 kB), the seen-item lists and metadata (8.5 MB total). Not committed; rebuilt by `scripts/export_model.py` |
| Index | exact inner-product search — FAISS `IndexFlatIP` when installed, NumPy otherwise. Both return the same ranking; the HNSW arm is only in the experiment's `index.md` |
| Output | 10 (or `k`) `{movie_id, title, genres, score}`, best first, scores are inner products |
| Licence | code MIT; MovieLens-1M is public research data (Harper & Konstan, 2011) with GroupLens' usage terms. No data or weights are committed |

## Intended use

* Demonstrating retrieval: the point of the project is that a two-tower model with a popularity prior
  beats both popularity and BPR-MF on the same split, and that the artifact the API serves is the
  model the report scores.
* Ranking a small catalogue for known users at ~1 ms per request, and embedding a *new* user from
  their stated demographics and a handful of liked films.
* A worked example of honest reporting: one seed rebuilt on a different device, measured separately.

## Out of scope — do not use it for

* **Production recommendations.** recall@20 of 0.10 means 90% of each user's held-out positives are
  not in the top 20. It is a retrieval demonstration, not a product ranker.
* **Any catalogue other than MovieLens-1M.** Item ids are MovieLens ids (1–3952); the user space is
  the 6,040 MovieLens users. Nothing generalises.
* **Users without a MovieLens id** except through `/recommend/cold`, which is trained on
  id-dropout and evaluated only as a side effect (see Limitations).
* **Fairness or policy decisions.** The cold endpoint consumes gender, age band and occupation;
  those are MovieLens' own binned fields, and using them for anything other than this demo is not
  supported by any evaluation in this project.

## Data

MovieLens-1M: 1,000,209 ratings, 6,040 users, 3,883 items, 1–5 stars, 2000–2003. A rating ≥ 4 is a
positive (575,281 of them); every rating is "seen" and excluded from ranking. Global temporal split
on positives 80/10/10 — train 800,164 ratings, validation 100,024, test 100,021. 1,103 validation
and 1,188 test users have at least one positive. Counts: `reports/kaggle_t4/data_summary.md`.

## Metrics

Three numbers, kept apart.

**Served rebuild — what this artifact is.** Measured through `movierec.serving.Recommender` after
training `two_tower_pp` seed 0 with the committed config on this machine (CUDA, torch 2.11.0+cu128):

| | recall@10 | recall@20 | recall@50 | ndcg@10 | ndcg@20 | coverage@20 |
|---|---|---|---|---|---|---|
| served rebuild (seed 0) | 0.0614 | 0.1000 | 0.1874 | 0.2217 | 0.2086 | 0.1267 |

Validation: early stopping at epoch 1 of 5 run, val recall@20 0.0923; prior weight **0.05**, chosen on
validation recall@10 0.0664.

**Committed seed 0 — copied from `reports/kaggle_t4/results.jsonl`, unedited:**

| | recall@10 | recall@20 | recall@50 | ndcg@10 | ndcg@20 | coverage@20 |
|---|---|---|---|---|---|---|
| committed (seed 0) | 0.0638 | 0.1070 | 0.2014 | 0.2309 | 0.2198 | 0.1046 |

Early stopping there picked epoch 2 of 6, val recall@20 0.0910, prior weight 0.1.

**Published headline — the 3-seed mean ± std from `reports/kaggle_t4/results.md`:**
recall@10 0.062 ± 0.004, recall@20 0.105 ± 0.002, ndcg@20 0.213 ± 0.007.

### The rebuild is slightly weaker, and that is reported, not smoothed over

The served checkpoint is 0.0024 lower on recall@10 and 0.0070 lower on recall@20 than the committed
seed-0 checkpoint, and its recall@20 is below all three committed seeds (0.1070, 0.1025, 0.1064).
The cause is visible in the logs: `set_seed` fixes the initialisation, but cuDNN kernels are not
bit-reproducible across devices, so the validation recall curve differed, early stopping fired at
epoch 1 instead of 2, and the prior grid picked 0.05 instead of 0.1. Nothing was tuned after seeing
the test score — the test split was scored once, after the artifact was written.

Both numbers stand: the published headline is the mean over three seeds from the committed run and
is **not** replaced by this rebuild, and the service is documented as what it is — one seed, rebuilt
from git, measured through the serving path.

### Against the simple baselines

From the committed run (3 seeds), the model being served is above both baselines on the same split:

| comparison | recall@20 diff | 95% CI (paired bootstrap over users) |
|---|---|---|
| two_tower_pp − popularity | +0.0131 | [+0.0084, +0.0186] |
| two_tower_pp − bpr_mf | +0.0081 | [+0.0034, +0.0129] |

The rebuild's 0.1000 still clears popularity's 0.0922 and BPR-MF's 0.097, so the claim the service
makes survives the rebuild even though its own number is lower.

## Why there is no confidence threshold

The returned score is an inner product between a user vector and an item vector. It is not a
probability, it is not calibrated, and a warm user's scale differs from a cold user's. Any cut-off
would be a number chosen for an endpoint that has no way to validate it, so the API returns top-k
and the model card says the scores are only comparable *within one response*. It does reject
requests it cannot answer honestly: unknown user 404, bad age/occupation 422, `k` outside 1–100 422.

## Limitations

* **One seed served, and it is not the best one.** See above. The seed spread (0.004 on recall@10)
  is larger than the rebuild's shortfall on that metric, but recall@20 is genuinely lower.
* **Cold users are a side effect, not a result.** `id_dropout` makes the unknown-user embedding
  trainable and 611 validation / 195 test users are cold, but the report never scores
  `/recommend/cold` as its own condition; treat its output as a demonstration.
* **Cold items are invisible.** `cold_item_recall@k` is 0.000 at every k for this arm — items with
  no training ratings cannot be retrieved by an id-based tower. `two_tower` (shared history) has
  0.020; it was not chosen because it is worse overall.
* **Popularity bias is real.** coverage@20 is 12.7% of the catalogue; the prior exists precisely
  because the raw model's ranking was *less* popular than users' actual behaviour.
* **Scores are stable only within a response.** See above.
* **`meta.json` carries per-user seen lists**, i.e. the training and validation interaction history
  in plain text. It is 8.5 MB of pseudonymous user ids; it is an artifact, not a public dataset.

## Ethical considerations

MovieLens user ids are pseudonymous but the rating histories are behavioural data, and the cold
endpoint takes gender, age band and occupation — three protected-adjacent attributes. They are used
because the study is about whether side features help retrieval, and the ablation
(`two_tower_nofeat`, recall@20 0.077) shows they do. That is not a justification for using them in a
product. Serving logs record the user id, `k` and the top item, never the demographics or the
history; the seen lists are read from the artifact and never written back.

## Maintenance

* Rebuild: `python scripts/export_model.py --config configs/serve.yaml` — downloads MovieLens-1M if
  `data/` is empty, trains two_tower_pp seed 0, writes `artifacts/serve/` with `metrics.json` and
  `metadata.json` (git SHA, dataset summary, per-file sizes, library versions).
* The artifact is 13 MB; `/ready` and `/model` report the checkpoint SHA-256 so a deployed copy can
  be matched against the one that was measured.
* If the served model should change (e.g. to `two_tower`, which retrieves cold items), change
  `model:` in `configs/serve.yaml`, re-run the export, and update this card — the report is the
  record of the comparison, not a place to edit.
