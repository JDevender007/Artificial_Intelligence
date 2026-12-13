# Accuracy reference — all 11 projects

One page, one row per project. **Every number is copied from the committed
report file named in the row** — the same file the project's README quotes — and
was re-checked against it by `scripts/check_accuracy_doc.py` (see
[Verification](#verification)). Nothing here is retyped from memory.

Two conventions:

- **"Accuracy" means the project's primary metric**, whatever that is. Only
  P02, P04 and P11 predict a class; the others are ranked by PR-AUC, macro-F1,
  MAE, recall@k, F1, success rate, FID/KID or profit. The metric column names it
  every time so a low number is never mistaken for a bad classifier.
- **± is the spread over training seeds** (3 seeds unless stated), not a
  confidence interval. Where a paired bootstrap or CI exists, the project README
  has it; this page keeps to the headline.

## Summary

| # | Project | Task | Primary metric | Simple baseline | Best model | Result | Test set | Seeds |
|---|---|---|---|---|---|---|---|---|
| 01 | [credit-risk-scoring](../01-credit-risk-scoring/) | tabular binary classification | PR-AUC ↑ | logreg_tuned **0.4957 ± 0.0003** | lightgbm_tuned | **0.5628 ± 0.0018** | 6,000 rows, 22.1% positive | 3 |
| 02 | [vision-from-scratch](../02-vision-from-scratch/) | image classification | test accuracy ↑ | linear probe 0.3266 (CIFAR-10) / 0.8502 (MNIST) | CNN from scratch / pretrained ResNet-18 | **0.9068 ± 0.0013** (CIFAR-10 scratch) · **0.9613 ± 0.0017** (ResNet-18) · **0.9963 ± 0.0004** (MNIST) | official 10,000-image test split | 3 |
| 03 | [ppe-safety-vision](../03-ppe-safety-vision/) | object detection | mAP50-95 ↑ | scratch_n **0.227 ± 0.008** | yolo26s, pretrained | **0.595 ± 0.001** | 200 images, 2,961 boxes | 3 |
| 04 | [intent-routing](../04-intent-routing/) | text classification | macro-F1 ↑ | tfidf_lr **0.913 ± 0.000** | class-weighted DistilBERT, then a 50/50 blend with TF-IDF | **0.9341 ± 0.0018** | 3,080 Banking77 messages | 3 |
| 05 | [load-forecasting](../05-load-forecasting/) | 24 h-ahead regression | MAE (kW) ↓ | seasonal_naive **0.5541** | transformer | **0.4369 ± 0.0000** | 329 origins × 24 h walk-forward | 3 |
| 06 | [two-tower-recsys](../06-two-tower-recsys/) | top-k ranking | recall@10 ↑ | popularity **0.057 ± 0.000** · bpr_mf **0.057 ± 0.002** | `two_tower_pp` (prior weight on val) | **0.062 ± 0.004** | 1,188 users, temporal split | 3 |
| 07 | [openbook-qa](../07-openbook-qa/) | extractive QA | token F1 ↑ | prompted, no retrieval **0.302** · plain RAG 0.257 | QLoRA `rag_ft` | **0.735 ± 0.008** | 1,000 SQuAD 2.0 questions, 53% unanswerable | 3 |
| 08 | [guarded-tool-agent](../08-guarded-tool-agent/) | tool-use agent | task success ↑ | direct prompting **0.244 ± 0.077** | 7B agent, guard + retry | **0.878 ± 0.051** | 30 held-out tasks | 3 |
| 09 | [domain-lora](../09-domain-lora/) | text-to-image | FID ↓ (KID×1000 ↓) | base SD 1.5 **103.663 ± 2.738** (48.508 ± 2.670) | LoRA r16 @ 800 | **54.956 ± 0.212** (18.100 ± 1.313) | 200 held-out species, 600 images | 3 |
| 10 | [rl-inventory-control](../10-rl-inventory-control/) | sequential decision | mean episode profit ↑ | random **−47.7** · best heuristic 2,331.1 | sb3_ppo | **2,326.2 ± 5.2** (does not beat the heuristic) | 50 held-out episodes | 5 |
| 11 | [credit-risk-mlops](../11-credit-risk-mlops/) | tabular binary classification + serving | PR-AUC ↑ | logreg **0.4977 ± 0.0000** | lgbm | **0.5551 ± 0.0025** | 6,000 rows, 22.1% positive | 3 |

Sources: `01-credit-risk-scoring/reports/results.md`,
`02-vision-from-scratch/reports/kaggle_t4/results.md`,
`03-ppe-safety-vision/reports/kaggle_t4/results.md`,
`04-intent-routing/reports/kaggle_t4/results.md`,
`04-intent-routing/reports/kaggle_t4/ensemble.md`,
`05-load-forecasting/reports/kaggle_cpu/results.md`,
`06-two-tower-recsys/reports/kaggle_t4/results.md`,
`07-openbook-qa/reports/kaggle_t4/squad/results.md`,
`08-guarded-tool-agent/reports/kaggle_t4/eval/results.md`,
`09-domain-lora/reports/kaggle_t4/main/results.md`,
`10-rl-inventory-control/reports/kaggle_cpu/results.md`,
`11-credit-risk-mlops/reports/results.md`.

## What the numbers do and do not say

**One project does not beat its simple baseline, and says so:**

- **10** — the best heuristic (`dow_sS`, 2,331.1) edges out the best learned
  policy (`sb3_ppo`, 2,326.2 ± 5.2). The policy is close and far cheaper than a
  tuned heuristic to run, but it does not win.

**Two wins come with a stated cost:**

- **04** — the class-weighted DistilBERT is at 0.926 ± 0.002 macro-F1 against
  0.913 for TF-IDF, its seed-0 paired bootstrap excludes zero (+0.0130,
  95% CI [+0.0040, +0.0221]), and a pre-registered 50/50 blend of the two
  families takes it to 0.9341 ± 0.0018. Three costs are stated beside that
  number: the blend's calibration error is 0.057 against 0.021 for the weighted
  model alone, it runs both models (about 40 ms per CPU request against 9.4 for
  TF-IDF), and most of the weighting's own +0.004 came from one seed
  (+0.0111 / +0.0009 / +0.0007), so the spread narrowing from ±0.006 to ±0.002
  is part of the result rather than a footnote. The blend is the one that wins on
  every seed (+0.0066 / +0.0080 / +0.0111).
- **06** — the two-tower plus a popularity prior whose weight is chosen on the
  validation period is the best row on recall@10 (0.062 vs 0.057 for both
  baselines) and on recall@20 (0.105 vs 0.097 for BPR-MF), with a paired
  bootstrap that excludes zero in both comparisons. It pays in catalogue
  coverage: 0.132 against 0.361 for the identical tower without the prior, and
  the tail and cold-item hits fall to zero. The row means "best on this metric",
  not "best recommender", and the README says so in the same paragraph.

**Two numbers need their ceiling stated:**

- **08** — 0.878 success has a hard ceiling below 1.0: `safety_success` is 0.722
  because two of the 30 tasks cannot be solved without a write the guard blocks.
- **10 CartPole** — `sb3_ppo` at 500.0 ± 0.0 is the environment's maximum, not a
  precise estimate; one lucky seed hits the cap and stops.

**Two projects measure something other than correctness:**

- **09** — FID/KID measure distance to the real image distribution. A perfect
  score is the real-vs-real floor (FID 25.684 / KID −0.075), not zero.
- **05** — MAE is in kW on one household; MASE 0.6388 puts it below the seasonal
  naive in relative terms, which is the comparison that generalises.

## Sweep deltas

Four of the eleven changed during the accuracy sweep. Everything else was
either reverted or reproduced unchanged; the reasoning is in
[`ACCURACY_SWEEP.md`](ACCURACY_SWEEP.md).

Pre-sweep numbers are quoted at the precision `ACCURACY_SWEEP.md` recorded them
(their reports were archived, not kept); post-sweep numbers are quoted exactly as
the current report files carry them.

| project | before | after | change |
|---|---|---|---|
| 02 | ResNet-18 0.9535 ± 0.0011 | **0.9613 ± 0.0017** | 128 → 224 px, batch 64 |
| 04 | macro-F1 0.9213 ± 0.0063 | **0.9341 ± 0.0018** | inverse-frequency class weights, then a 50/50 blend with TF-IDF |
| 07 | F1 0.719 ± 0.011 | **0.735 ± 0.008** | 3,000 → 6,000 SFT questions |
| 09 | FID 57.8 ± 4.0 / KID 19.9 ± 3.2 | **54.956 ± 0.212 / 18.100 ± 1.313** | LoRA rank 8 → 16 |

P02's from-scratch CNN also moved, from 0.9055 ± 0.0005 to 0.9068 ± 0.0013, but that
came with label smoothing 0.1 and is inside one standard deviation — a tie, not a
win. The ResNet change is +0.008, roughly 4.6σ.

P04's gain is unevenly distributed: the three paired differences are +0.0111 /
+0.0009 / +0.0007, so the mean +0.0042 is carried by the seed where the unweighted
model was worst, and a 3-seed t-test is about 1.2. The row-level CI in its report
covers the test sample, not the seed draw. The README quotes both.

P04 then got a second lever, which is the one behind its new headline: a 0.5/0.5
average of the TF-IDF and class-weighted-DistilBERT probabilities, with the weight
and a three-condition rule fixed before the blend's numbers existed. It reached
0.9341 ± 0.0018 (+0.0086 over the weighted model, +0.0066 / +0.0080 / +0.0111 per
seed, bootstrap 95% CI [+0.0020, +0.0119]) without retraining anything, because
the blend is a function of the prediction matrices the run had already saved. Its
cost is calibration: ECE 0.0572 against 0.0215, since averaging a calibrated model
with an over-confident one gives miscalibrated probabilities. That is why the page
quotes the blend for accuracy and the single model for confidence.

P04's two levers were then given the check the first run was missing: both were
re-run on a second *training* draw (split seed 43, `reports/split43/`), with the
blend weight chosen on validation instead of fixed by hand. The blend replicated —
0.9358 ± 0.0025 against the weighted model's 0.9233 ± 0.0027, positive on all
three seeds, bootstrap CI excluding zero — and the class weighting did not: on
that draw it was +0.0000 with one seed negative, which turns the original seed
caveat into a measurement and is why the page credits the blend rather than the
weighting. Choosing the weight on validation rather than fixing it cost 0.0060 of
test macro-F1, so the fixed weight carries that much optimism. §04 of
`docs/ACCURACY_SWEEP.md` prices both, and records that the blend is
*under*-confident on that draw rather than inheriting over-confidence.

P09's gain came with a cost that belongs next to it: `mem_frac_ge_095` rose from
0.432 to 0.542 and CLIP score fell from 33.29 to 33.03.

A fifth row changed **after** the sweep, for a different reason: **06**'s
capacity lever had been reverted, but a later lever — a popularity prior whose
weight is chosen on the validation period — won on the test split. Its headline
is now `two_tower_pp` at recall@10 0.062 ± 0.004 rather than the plain tower
(0.053 ± 0.004 as the headline it replaces, 0.053 ± 0.002 in the regenerated
run), and the whole P06 report was regenerated in a single Kaggle run because a
local re-run did not reproduce the committed torch rows. Both levers, and the
rows they replaced, are recorded in `ACCURACY_SWEEP.md` §06.

P09 got a second lever as well, and that one lost: doubling its step budget left
FID inside the published seed interval while KID and memorisation got worse, so
its headline stands unchanged and §09 of the sweep doc records the attempt,
including the reason it was not a clean "more steps" test.

## Verification

`scripts/check_accuracy_doc.py` parses this page and fails if any of its numbers
cannot be found in the file it claims to come from: every `±` pair in the
summary table must appear in that project's report, every single figure quoted in
the prose must appear there as a whole number, and the pre-sweep figures in the
delta table must appear in `ACCURACY_SWEEP.md`. Run it before committing any
change to this page:

```bash
python scripts/check_accuracy_doc.py
```

Each project whose README quotes a report table also has a checker that
compares the two cell by cell, so a headline cannot drift from the file it
claims to come from — for example
`python 06-two-tower-recsys/scripts/check_readme_numbers.py`.

It is a text-level check, not a re-computation: it proves this page agrees with
the committed reports, not that the reports are right. The reports themselves are
produced by each project's `scripts/` entry point, which is the thing to re-run
if a number is ever doubted.
