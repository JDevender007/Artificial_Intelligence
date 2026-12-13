# Model card — served intent router (P04)

Last updated 2026-12-13. Covers `textclf.serving` and the service in `textclf.api`.

## Which model this card is about

The project's published headline is a **50/50 blend of DistilBERT and TF-IDF + logistic
regression: 0.9341 ± 0.0018 macro-F1** over 3 seeds on the Banking77 test split. The DistilBERT
weights were produced on a Kaggle T4 and are not in this repository, so that model cannot be
rebuilt or served from a clean checkout.

The service therefore ships the **linear half of the blend**, which trains locally in about four
minutes on one CPU core, and measures itself honestly:

| | |
|---|---|
| Task | 77-way intent classification of banking support messages |
| Served model | TF-IDF (word 1–2-grams + char 2–5-grams, 42,033 features) + multinomial logistic regression, C=20 selected on validation macro-F1 |
| Served metrics | **macro-F1 0.9126, accuracy 0.9123, ECE 0.0632** on the 3,080-message test split (measured 2026-12-13 on this machine; matches `reports/baselines_local/results.md` to four decimals) |
| Routing | threshold **0.78**, chosen on validation; coverage 0.7620, accuracy on auto-routed messages **0.9842**, 23.8% of messages handed to a human |
| Licence | code MIT; Banking77 is released by PolyAI for research use — check its terms before commercial use. No weights are committed |

This is not a stand-in for the headline: it is 0.0215 macro-F1 below the blend and 0.014 below
`distilbert_cw`. It is the part of the comparison that is reproducible from git alone, and the
numbers above are its own.

## Intended use

* Demonstrating the TF-IDF baseline, the validation-selected C, and a confidence-gated
  human hand-off that is measured rather than asserted.
* Serving experiments where a 4-minute CPU train and a ~2 ms/message inference budget matter.
* Regression testing of the routing contract (threshold semantics, label mapping, validation).

## Out of scope — do not use it for

* Any real customer-support automation without a human on the low-confidence path. Accuracy is
  0.913 overall, meaning roughly 1 in 11 messages is routed to the wrong intent; the threshold
  exists precisely so that the confident 76% can be automated and the rest cannot.
* Intents outside Banking77's 77 labels. The model always returns one of them.
* Non-English text, or messages with heavy typos/code-switching, which were not evaluated.
* Treating the confidence as a probability you can multiply across messages without checking
  calibration: ECE is 0.063, and it is the over-confident family in the blend.

## Training data

* Banking77 (PolyAI-LDN). 13,083 rows in total; 10,003 used here (9,002 train + 1,001
  validation, stratified by intent with `split_seed=42`), 3,080 official test rows, 40 per class.
  Mean message length 11 words; 95th percentile 24.
* Seven test messages are exact case-insensitive duplicates of train texts (reported in
  `reports/kaggle_t4/data_summary.md`); with 40 per class this cannot move a headline, but it is
  a small optimistic bias.
* No class weighting, no augmentation, no external data.

## Metrics

Measured by `scripts/export_model.py` on this machine, one fit (logistic regression is
deterministic given the data and `random_state`):

| metric | value | note |
|---|---|---|
| macro-F1 | 0.9126 | test split, 77 classes |
| accuracy | 0.9123 | |
| ECE | 0.0632 | 15 equal-width bins on top-1 confidence |
| coverage @ 0.78 | 0.7620 | share of test messages auto-routed |
| accuracy on auto-routed | 0.9842 | the number the threshold buys |

Validation chose C=20 from the committed grid (1…200); the next-best C=10 scored 0.9203 and
C=50 0.9169 on validation macro-F1. Reported reference points from the published run:
`distilbert_cw` 0.9256 ± 0.0022, blend 0.9341 ± 0.0018, and the same TF-IDF baseline
0.9126 ± 0.0000 — the served measurement agrees with the published baseline, which is the check
that this path is the same model.

## Limitations

* **The threshold is selected and evaluated on the same distribution.** The C and the threshold
  are chosen on validation, then coverage and auto-accuracy are measured on test. That is a
  single held-out evaluation, but the 0.9842 figure will drift with traffic.
* **Confidence is miscalibrated** (ECE 0.063). The threshold compensates for it on this data; do
  not read a 0.80 as "80% likely correct" in another domain.
* **Label imbalance is mild but real**: classes have 32–168 training rows, so rare intents will
  be weaker than the average. See `reports/baselines_local/per_class.md`.
* **No OOD detection.** A message about something else is still mapped to an intent; the only
  guard is that its confidence is often low.
* Served model ≠ headline model. Do not quote 0.9341 for this service.

## Ethical considerations

Customer messages can contain account numbers, names and financial details. The service logs
counts, predicted intents and route decisions — never the message text. No PII is stored by the
service itself; the caller controls retention. The 23.8% human path is a privacy benefit too:
those messages are seen by a person rather than being filed automatically and forgotten.

## Maintenance

* Rebuild: `python scripts/export_model.py --config configs/serve.yaml` (reads
  `data/raw/{train,test}.csv`, writes `artifacts/model.joblib` + `metrics.json`).
* The threshold policy lives in `configs/serve.yaml`; changing `min_coverage` changes how much
  traffic is automated and needs a new measurement.
* Retrain the headline: Kaggle notebook per the README; not runnable locally without a GPU.
