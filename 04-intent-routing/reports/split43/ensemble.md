# Ensembling the two families: the pre-registered 50/50 blend

**Verdict: ADOPTED.** mean_higher=pass ci_excludes_zero=pass majority_of_seeds=pass

This is not a new model and nothing was retrained. The blend averages the test probability matrices this same run saved (`preds/tfidf_lr_s<seed>.npy`, `preds/distilbert_cw_s<seed>.npy`), so every number below is a function of predictions already on disk. Regenerate with `python scripts/ensemble_report.py --run outputs/banking77 --out reports/kaggle_t4`.

The rule was written into `configs/banking77.yaml` before this file's numbers existed: the weight is fixed at 0.5 (nothing is selected on the test set) and adoption needs all three of a higher 3-seed mean, a seed-0 paired bootstrap that excludes 0, and a win on at least two of the three seeds.

## Mean ± std over seeds

| model | macro-F1 | accuracy | ECE |
|---|---|---|---|
| tfidf_lr (baseline) | 0.9140 ± 0.0000 | 0.9136 ± 0.0000 | 0.0148 ± 0.0000 |
| distilbert_cw (incumbent) | 0.9233 ± 0.0027 | 0.9232 ± 0.0027 | 0.0251 ± 0.0022 |
| **blend 50/50** | **0.9358 ± 0.0025** | **0.9358 ± 0.0024** | **0.0397 ± 0.0048** |

## Per seed

| seed | distilbert_cw | blend | blend − cw | blend − tfidf | only blend right | only cw right | both wrong |
|---|---|---|---|---|---|---|---|
| 0 | 0.9241 | 0.9358 | +0.0116 | +0.0218 | 60 | 24 | 174 |
| 1 | 0.9255 | 0.9334 | +0.0079 | +0.0194 | 54 | 29 | 176 |
| 2 | 0.9203 | 0.9383 | +0.0180 | +0.0243 | 71 | 15 | 175 |

## The rule

- mean: 0.9358 vs 0.9233 (+0.0125) — **pass**
- seed-0 paired bootstrap (1,000 resamples): +0.0116, 95% CI [+0.0061, +0.0176], p(not better) 0.000 — **pass**
- seeds won: 3 of 3 — **pass**

## Weight sensitivity (diagnostic only)

| tfidf weight | blend macro-F1 (mean) |
|---|---|
| 0.1 | 0.9254 |
| 0.2 | 0.9287 |
| 0.3 | 0.9304 |
| 0.4 | 0.9343 |
| 0.5 | 0.9358 ← pre-registered |
| 0.6 | 0.9343 |
| 0.7 | 0.9285 |
| 0.8 | 0.9249 |
| 0.9 | 0.9180 |

This sweep is not a search. The shipped weight is the pre-registered 0.5, and the curve confirms the choice was not on a cliff: 0.4-0.6 all land within 0.0015 of the 0.5 value. The maximum of the curve is 0.9358 at a tfidf weight of 0.5, i.e. +0.0000 over the pre-registered point. That gap is smaller than the seed spread, and it is not adopted: choosing it would be selecting on the test set.

## Weight chosen on validation, then scored once on test

`preds/val/` holds the validation probabilities, so the weight can be chosen the way it would have to be on a new dataset: maximise macro-F1 on the 1,001-row validation split, then apply that single weight to the test set. Ties go to the weight closest to 0.5, which is part of the pre-registration: a flat validation curve must not pick an extreme weight.

| seed | weight chosen on val | test macro-F1 at that weight | test at the fixed 0.5 |
|---|---|---|---|
| 0 | 0.15 | 0.9276 | 0.9358 |
| 1 | 0.35 | 0.9299 | 0.9334 |
| 2 | 0.35 | 0.9319 | 0.9383 |

Validation picked 0.50 on 0 of 3 seeds (weights 0.15, 0.35, 0.35; largest disagreement 0.35). Scored once on test, those weights give 0.9298 ± 0.0021, against 0.9358 ± 0.0025 for the fixed 0.5, i.e. **-0.0060**. So the fixed 0.5 is **not** where validation put the weight: the hand-picked value is worth +0.0060 of test macro-F1 that an honest selection procedure would not have found. That is the optimism in the hand-picked number, and it is larger than the seed spread of ±0.0025.

The corroboration rule written into `configs/banking77_split43.yaml` before this run asked only that the validation-chosen blend beat `distilbert_cw` on the 3-seed mean and on at least two of three seeds: 0.9298 vs 0.9233 (+0.0065), won on 3 of 3 seeds (+0.0035/+0.0045/+0.0116) — **pass** (mean_beats_incumbent=pass, majority_of_seeds=pass).

## What the blend costs

**Calibration.** The blend is the worst calibrated of the three (ECE 0.0397 against 0.0251 for `distilbert_cw` and 0.0148 for `tfidf_lr`), and the mechanism is not the one the split-42 report described: here TF-IDF is the *better* calibrated member, so this is not inherited over-confidence. The mean top probability shows what happens instead — the blend averages 0.8970 against an accuracy of 0.9358, i.e. -0.0388, while the two members sit at -0.0106 (TF-IDF) and -0.0060 (distilbert_cw). Averaging two probability vectors pulls confidence towards the middle while the blend's accuracy rises, so its confidence ends up **below** its accuracy — it is under-confident, and the ECE is large because that gap is systematic rather than random. The conclusion survives the change of mechanism — **accuracy first -> blend; a trustworthy confidence score for the human hand-off -> `distilbert_cw` alone** — but it is an under-confidence problem here, which is a different fix (temperature scaling with T < 1) and has not been tested.

**Serving.** It is the only option here that runs both models: about 42 ms per request on the 4-core CPU (10.9 ms TF-IDF + 30.6 ms DistilBERT, arithmetic on the measured latency rows rather than a separate measurement) and roughly 72 texts/s in batches of 32, against 2,062 for TF-IDF alone and 75 for DistilBERT alone. There is no weight to tune and no extra training, but the serving cost is additive.

## What this does not show

- **Two data draws, one test set.** This run re-drew the train/validation split (`split_seed` 43 against the committed 42), so every model was trained and validated on different rows — but Banking77 has a single official test set, so this corroborates the result on a second data draw, not on unseen test data. The hypothesis still originated in split 42's error analysis.
- **Test-sample noise only.** The bootstrap resamples the 3,080 test messages; it does not resample seeds or data. The three per-seed differences are the seed-level evidence, and they are all positive.
- **Two members, one weight.** Other combinations (three-model averages, confidence-weighted routing, stacking) were not tried. A routing rule would have a threshold to tune and would need validation predictions; this run did save those, so the threshold is one run away.
