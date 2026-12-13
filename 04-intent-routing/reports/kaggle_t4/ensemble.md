# Ensembling the two families: the pre-registered 50/50 blend

**Verdict: ADOPTED.** mean_higher=pass ci_excludes_zero=pass majority_of_seeds=pass

This is not a new model and nothing was retrained. The blend averages the test probability matrices this same run saved (`preds/tfidf_lr_s<seed>.npy`, `preds/distilbert_cw_s<seed>.npy`), so every number below is a function of predictions already on disk. Regenerate with `python scripts/ensemble_report.py --run outputs/banking77 --out reports/kaggle_t4`.

The rule was written into `configs/banking77.yaml` before this file's numbers existed: the weight is fixed at 0.5 (nothing is selected on the test set) and adoption needs all three of a higher 3-seed mean, a seed-0 paired bootstrap that excludes 0, and a win on at least two of the three seeds.

## Mean ± std over seeds

| model | macro-F1 | accuracy | ECE |
|---|---|---|---|
| tfidf_lr (baseline) | 0.9126 ± 0.0000 | 0.9123 ± 0.0000 | 0.0632 ± 0.0000 |
| distilbert_cw (incumbent) | 0.9256 ± 0.0022 | 0.9254 ± 0.0021 | 0.0215 ± 0.0019 |
| **blend 50/50** | **0.9341 ± 0.0018** | **0.9341 ± 0.0018** | **0.0572 ± 0.0019** |

## Per seed

| seed | distilbert_cw | blend | blend − cw | blend − tfidf | only blend right | only cw right | both wrong |
|---|---|---|---|---|---|---|---|
| 0 | 0.9256 | 0.9322 | +0.0066 | +0.0196 | 40 | 19 | 190 |
| 1 | 0.9278 | 0.9357 | +0.0080 | +0.0231 | 43 | 18 | 180 |
| 2 | 0.9234 | 0.9345 | +0.0111 | +0.0219 | 48 | 14 | 188 |

## The rule

- mean: 0.9341 vs 0.9256 (+0.0086) — **pass**
- seed-0 paired bootstrap (1,000 resamples): +0.0066, 95% CI [+0.0020, +0.0119], p(not better) 0.002 — **pass**
- seeds won: 3 of 3 — **pass**

## Weight sensitivity (diagnostic only)

| tfidf weight | blend macro-F1 (mean) |
|---|---|
| 0.1 | 0.9270 |
| 0.2 | 0.9286 |
| 0.3 | 0.9302 |
| 0.4 | 0.9335 |
| 0.5 | 0.9341 ← pre-registered |
| 0.6 | 0.9345 |
| 0.7 | 0.9328 |
| 0.8 | 0.9265 |
| 0.9 | 0.9187 |

This sweep is not a search. The shipped weight is the pre-registered 0.5, and the curve confirms the choice was not on a cliff: 0.4-0.6 all land within 0.0006 of the 0.5 value. The maximum of the curve is 0.9345 at a tfidf weight of 0.6, i.e. +0.0003 over the pre-registered point. That gap is smaller than the seed spread, and it is not adopted: choosing it would be selecting on the test set.

## What the blend costs

**Calibration.** This is the real cost and it is large. The blend's ECE is 0.0572 against 0.0215 for `distilbert_cw` alone — the accuracy gain is bought by mixing in the over-confident TF-IDF probabilities, whose ECE is 0.0632. A probability average of a calibrated and a miscalibrated model is miscalibrated. So the two rows answer two different questions: **accuracy first -> blend; a trustworthy confidence score for the human hand-off -> `distilbert_cw` alone**, or the blend after temperature scaling, which has not been tested here.

**Serving.** It is the only option here that runs both models: about 40 ms per request on the 4-core CPU (9.4 ms TF-IDF + 30.3 ms DistilBERT, arithmetic on the measured latency rows rather than a separate measurement) and roughly 76 texts/s in batches of 32, against 2,343 for TF-IDF alone and 78 for DistilBERT alone. There is no weight to tune and no extra training, but the serving cost is additive.

## What this does not show

- **One split.** Every number is measured on the fixed test split, and the hypothesis came from that split's error analysis (198 disagreements against a net gain of 40). The weight and the three conditions were fixed before the blend's numbers existed, which is what stops this being a search. A second training draw has since been run (`reports/split43/`) and it replicates the blend; this report remains the split-42 record.
- **Test-sample noise only.** The bootstrap resamples the 3,080 test messages; it does not resample seeds or data. The three per-seed differences are the seed-level evidence, and they are all positive.
- **Two members, one weight.** Other combinations (three-model averages, confidence-weighted routing, stacking) were not tried. A routing rule would have a threshold to tune and would need validation predictions this run did not save.
