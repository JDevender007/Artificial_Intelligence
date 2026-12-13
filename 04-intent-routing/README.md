# Banking77 intent routing: TF-IDF + LR vs DistilBERT

![CI](https://github.com/JDevender007/Artificial_Intelligence/actions/workflows/p4-ci.yml/badge.svg)

This project routes a customer's banking message to one of 77 intents (for example `card_arrival`, `lost_or_stolen_card`, `exchange_rate`). It compares a strong classic baseline with a fine-tuned transformer, a class-weighted version of that transformer, and a 50/50 blend of the two families — each adopted by a rule fixed before its numbers were read — on three axes: **quality** (macro-F1, accuracy, calibration), **speed** (latency on CPU and GPU) and **where each one fails** (by class, by message length, and on the examples they disagree on). The project ships a model card and a predict script that hands low-confidence messages to a human.

## Problem and success criteria

| | |
|---|---|
| Task | single-label text classification, 77 classes, short English messages |
| Primary metric | test **macro-F1**: every intent counts equally, which matches a support desk where rare intents still matter |
| Also reported | accuracy, ECE (15-bin calibration error), per-class F1, macro-F1 by length bucket, latency (ms per text at batch 1 and 32, CPU and GPU) |
| Baselines | `majority` (sanity floor) and `tfidf_lr`: word 1-2-gram + char 2-5-gram TF-IDF, then logistic regression with C picked on val |
| Main model | `distilbert_cw`: `distilbert-base-uncased` fine-tuned end to end with the loss weighted by inverse class frequency (normalised to mean 1 over the 77 train intents; max 64 tokens, early stopping on val macro-F1) |
| Best result | the 50/50 probability **blend** of `tfidf_lr` and `distilbert_cw`: 0.934 macro-F1, at the cost of calibration (ECE 0.057 against 0.021) and of running both models |
| Control | `distilbert`: the identical recipe with an unweighted loss, run in the same job so the lever is measured, not assumed |
| Levers | Both were fixed before their numbers were read. (1) The loss weighting: adopt only if the 3-seed test macro-F1 beats `distilbert` **and** the row-level paired bootstrap excludes 0. (2) The blend: fixed weight 0.5, adopt only if it beats `distilbert_cw` on the 3-seed mean, on the seed-0 bootstrap CI, and on at least 2 of 3 seeds. |
| Protocol | 3 seeds per model, mean ± std (ddof=1). One fixed split. The test set is scored once per run. A paired bootstrap (1,000 resamples) on seed 0 gives CIs for `distilbert_cw` − `tfidf_lr`, `distilbert_cw` − `distilbert` and `blend` − `distilbert_cw`. The blend is computed from the saved `preds/*.npy`, so it trains nothing. |

## Data

| | |
|---|---|
| Dataset | [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (Casanueva et al., 2020), downloaded as CSV from the PolyAI repository on the first run |
| Licence | **CC BY 4.0**: attribution required; commercial use allowed |
| Split | The official test split is our test set. Our val set is 10% of the official train split, stratified by intent (`split_seed=42`). C selection and early stopping use val only. |
| Size (computed) | train **9,002** / val **1,001** / test **3,080** messages, 77 intents. The training data is imbalanced (32-168 per intent); the test set is balanced (40 per intent). Messages are short: mean 11 words, median 9, 95th percentile 24 on test. 7 test messages exactly match (case-insensitive) a train message. |
| Statistics | `outputs/banking77/data_summary.md` is **computed** by `textclf.data.split_stats`; none of these numbers are typed in by hand. |

Privacy: the messages are written by crowd workers for the dataset, not taken from real customers, so they carry no real personal data. A deployed version would see real customer text; see the model card for PII handling.

## Approach

```mermaid
flowchart LR
    A[Banking77 CSV<br/>CC BY 4.0] --> B[stratified split<br/>train / val 10% / official test]
    B --> C1[majority]
    B --> C2[TF-IDF word+char<br/>+ LogisticRegression<br/>C chosen on val]
    B --> C3[DistilBERT fine-tune<br/>AdamW + warmup, fp16<br/>early stop on val]
    C3 --> C4[same recipe,<br/>inverse-frequency<br/>loss weights]
    C1 & C2 & C3 & C4 --> D[test: macro-F1, acc, ECE<br/>3 seeds, mean ± std]
    C2 & C3 & C4 --> E[latency<br/>CPU / GPU, batch 1 / 32]
    C2 & C3 & C4 --> F[error analysis<br/>per class, by length,<br/>confusions, bootstrap]
    C2 & C4 --> H[50/50 probability blend<br/>pre-registered, no retraining]
    D & E & F --> G[MODEL_CARD.md]
    H --> I[ensemble.md]
```

Trade-offs (one recommendation each):

- **Char n-grams in the baseline:** keep them. The train split spells one concept several ways (counted: "top up" 599, "top-up" 415, "topped up" 34, "topup" 14) and has typos such as "recieve" (4 rows). Char n-grams match these variants, which makes the baseline fair rather than a straw man.
- **DistilBERT over BERT-base:** it is about 40% smaller and faster at similar quality on short texts, which matters because latency is one of the three axes.
- **max_length 64:** on test the 95th percentile is 24 words, so 64 word pieces truncates almost nothing and halves the compute of 128.
- **Macro-F1 as the headline metric:** the test set is balanced, so accuracy and micro-F1 are close; macro-F1 makes sure a weak rare intent cannot hide behind easy ones.
- **Inverse-frequency class weights instead of resampling:** the train split has 35-187 rows per intent, so an unweighted loss lets the frequent intents set the decision boundary — the wrong objective for a balanced test set scored by macro-F1. Normalising the weights to mean 1 keeps the loss scale (and therefore the tuned lr) unchanged, and unlike oversampling it leaves the epoch length and the schedule alone. The weights exist only in training, so inference costs nothing.
- **Own LambdaLR warmup instead of `transformers.get_linear_schedule_with_warmup`:** this keeps the code independent of transformers' scheduler API, which has moved between releases.

Recent API notes:

- scikit-learn 1.8+: `LogisticRegression` no longer takes `multi_class`, and `penalty` is deprecated in favour of `l1_ratio`. The code passes neither; multinomial is the default.
- PyTorch 2.x: `torch.amp.GradScaler("cuda")` and `torch.autocast(device_type="cuda")` replace the old `torch.cuda.amp.*` names.
- PyYAML reads `1e-4` (no decimal point) as a string under YAML 1.1. The config loader casts float fields, and a test covers it.

## Repository structure

```
04-intent-routing/
├── configs/            banking77.yaml (full run), smoke.yaml (2k train rows, 1 epoch)
├── notebooks/          kaggle_run.ipynb (generated by scripts/make_notebook.py; it only calls the package)
├── scripts/            run_experiment.py, predict.py, ensemble_report.py, make_notebook.py, check_readme_numbers.py
├── src/textclf/
│   ├── config.py       dataclass configs, YAML + --set overrides, validation
│   ├── data.py         download, cleaning, stratified split, computed stats
│   ├── baselines.py    majority, TF-IDF + LR (C grid on val)
│   ├── bert.py         DistilBERT fine-tuning loop (fp16, warmup, early stopping, class weights)
│   ├── ensemble.py     probability blend + the pre-registered adoption rule
│   ├── metrics.py      macro-F1, ECE, per-class, by-length, confusions, paired bootstrap
│   ├── latency.py      p50/p95 ms per batch, ms per text, texts per second
│   ├── experiment.py   resumable model x seed loop, summaries, error analysis
│   └── model_card.py   renders MODEL_CARD.md from the computed results
├── tests/              31 pytest tests (fake 3-intent data; no network, no GPU)
└── reports/            copied results from the Kaggle run
```

## Setup and usage

```bash
uv venv --python 3.13 --system-site-packages .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -r requirements-dev.txt -e . --no-deps
.venv/Scripts/python.exe -m pytest -q
```

Run one experiment (all models, 3 seeds):

```bash
python scripts/run_experiment.py --config configs/banking77.yaml
```

Baselines only, on a laptop CPU:

```bash
python scripts/run_experiment.py --config configs/banking77.yaml --set "models=[majority, tfidf_lr]"
```

The DistilBERT run used a Kaggle T4; `notebooks/kaggle_run.ipynb` clones this repo and runs the same command. Predict with a threshold so that unsure messages go to a human:

```bash
python scripts/predict.py --run outputs/banking77 --model tfidf_lr --threshold 0.5 "my card still hasn't come"
python scripts/predict.py --run outputs/banking77 --model distilbert_cw --threshold 0.5 "my card still hasn't come"
python scripts/predict.py --run outputs/banking77 --model blend --threshold 0.5 "my card still hasn't come"
```

## Serving

`textclf.api` puts the router behind HTTP. It serves the **linear baseline**, not the headline
blend: the DistilBERT weights live in a Kaggle output and are not in git, so serving them would
mean shipping something nobody can rebuild. The linear model trains here in ~4 minutes and
measures itself.

```bash
pip install -r requirements-serve.txt
python scripts/export_model.py --config configs/serve.yaml   # artifacts/model.joblib + metrics.json
uvicorn textclf.api:app --port 8000
```

| endpoint | answers |
|---|---|
| `GET /health` | 200 while the process is alive — never touches the model, so a bad artifact cannot cause a restart loop |
| `GET /ready` | 200 with the model version once the artifact loads, 503 with the reason otherwise, plus pickle-version warnings |
| `GET /model` | label list, threshold, measured metrics, dataset SHA-256, library versions |
| `POST /predict` | `{"texts": [...], "top_k": 3, "threshold": 0.78}` → intent, confidence, alternatives and `route: auto\|human` |

Decisions worth knowing about:

- **The threshold is the product.** It is chosen on validation by maximising accuracy on
  auto-routed messages subject to routing at least 75% of them, then measured once on test:
  **76.2% coverage at 0.984 accuracy**, with 23.8% handed to a human. The rule is in
  `configs/serve.yaml` and ran before the test split was touched; without a coverage constraint
  it would route three easy messages and claim 100%.
- **Served ≠ published.** Measured here: macro-F1 0.9126, accuracy 0.9123, ECE 0.0632 — the same
  TF-IDF baseline as `reports/baselines_local/`, and 0.0215 below the 0.9341 blend. The service
  says this in `/model` and in [`MODEL_CARD.md`](MODEL_CARD.md).
- **No text is logged.** The request log records counts, predicted intents and route decisions.
  Customer messages can contain account details.
- **No artifact is committed** — it is a pickle of the pinned environment and is rebuilt by the
  export script. `requirements-serve.txt` pins scikit-learn to the version it was built with.

Operating notes are in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Results

Test set (3,080 messages), mean ± std over seeds 0, 1, 2 (ddof=1). Single models below, best single model in bold; the blend that beats all of them is in the next subsection. All rows come from one Kaggle run (Tesla T4, transformers 5.20.2, torch 2.11.0+cu130; see [`reports/kaggle_t4/env.txt`](reports/kaggle_t4/env.txt)). Raw tables: [`reports/kaggle_t4/`](reports/kaggle_t4/). The laptop baseline run in [`reports/baselines_local/`](reports/baselines_local/) gives identical TF-IDF numbers.

| model | macro-F1 | accuracy | ECE | seeds |
|---|---|---|---|---|
| majority | 0.000 ± 0.000 | 0.013 ± 0.000 | 0.987 ± 0.000 | 3 |
| tfidf_lr (C=20) | 0.913 ± 0.000 | 0.912 ± 0.000 | 0.063 ± 0.000 | 3 |
| distilbert (control) | 0.921 ± 0.006 | 0.921 ± 0.006 | 0.023 ± 0.005 | 3 |
| **distilbert_cw** | **0.926 ± 0.002** | **0.925 ± 0.002** | **0.021 ± 0.002** | 3 |

Per seed, `distilbert_cw` scored 0.9256 / 0.9278 / 0.9234 macro-F1 and the unweighted control 0.9145 / 0.9269 / 0.9227 (88 s and 87 s per seed on the T4, 67.0M parameters: the weights cost nothing measurable).

**Is the gain real?** Three comparisons, three different answers.

- **Against TF-IDF:** the mean gap is **+0.013 macro-F1** and it is positive on every seed (+0.0130 / +0.0152 / +0.0108). The seed-0 paired bootstrap (1,000 test resamples) gives **+0.0130, 95% CI [+0.0040, +0.0221]**, and 0.1% of resamples show no gain — so the weighted model's lead over the baseline is outside the test-sample noise. The *unweighted* model's lead was not: +0.0019 with a CI of [-0.0078, +0.0115], which spans zero.
- **Against the unweighted model:** the mean gain is +0.0042 (0.9213 → 0.9256) but it is not uniform: +0.0111 / +0.0009 / +0.0007. The seed-0 paired bootstrap gives +0.0111, 95% CI [+0.0065, +0.0167], yet across three paired differences a t-test is about 1.2. The honest reading is that the weighting removed the baseline's bad seed (0.9145 → 0.9256) and shrank the spread from ±0.0063 to ±0.0022, rather than lifting every seed equally. That is still worth having — the shipped model no longer depends on which seed you drew — but it is not the same claim as "class weighting is worth +0.004 on any dataset".
- **Why this row is the headline:** the rule was fixed before the numbers (see *Lever* above). Both conditions held, so `distilbert_cw` ships. The control stays in the table and the seed-level caveat stays in this paragraph rather than being averaged away.

The calibration win survives the weighting: ECE 0.021 against 0.063 for TF-IDF, about 3× lower, which is what the confidence-threshold hand-off relies on. The blend below spends it.

### Can the two families be combined?

They make different mistakes — see the error analysis below: 198 test messages are split between them while the net difference is 40 — which is the usual case for an ensemble. The rule was fixed in [`configs/banking77.yaml`](configs/banking77.yaml) before this section's numbers existed: average the two probability vectors 0.5/0.5 within a seed (no parameter tuned, nothing selected on the test set), and adopt only if the 3-seed mean beats `distilbert_cw` **and** the seed-0 paired bootstrap excludes 0 **and** it wins on at least two of the three seeds. Nothing is retrained: the blend is a function of the `preds/*.npy` matrices this run saved, so its report ([`reports/kaggle_t4/ensemble.md`](reports/kaggle_t4/ensemble.md)) is regenerated by one command.

| model | macro-F1 | accuracy | ECE |
|---|---|---|---|
| tfidf_lr | 0.913 ± 0.000 | 0.912 ± 0.000 | 0.063 ± 0.000 |
| distilbert_cw | 0.926 ± 0.002 | 0.925 ± 0.002 | **0.021 ± 0.002** |
| **blend 50/50** | **0.934 ± 0.002** | **0.934 ± 0.002** | 0.057 ± 0.002 |

All three conditions held: **+0.0086** macro-F1 (0.9256 → 0.9341), positive on every seed (+0.0066 / +0.0080 / +0.0111), and the seed-0 paired bootstrap is **+0.0066, 95% CI [+0.0020, +0.0119]**. Unlike the class-weight result, this one is not carried by a single seed. The model card describes the trained models; the blend is a serving-time combination with its own report.

Three costs, stated rather than buried:

- **Calibration is the price of the accuracy.** ECE 0.057 against 0.021 for `distilbert_cw`, because averaging a calibrated model with the over-confident TF-IDF (ECE 0.063) produces miscalibrated probabilities. The two rows answer different questions: accuracy first → the blend; a trustworthy confidence for the human hand-off → `distilbert_cw` alone.
- **Serving is additive:** about 40 ms per request on the 4-core CPU (9.4 ms + 30.3 ms, arithmetic on the measured rows) and roughly 76 texts/s in batches of 32, against 2,343 for TF-IDF alone and 78 for `distilbert_cw` alone.
- **One split.** The idea came from this split's error analysis. Fixing the weight and the rule in advance is what keeps it from being a search, but a second split is the real test. That test has now been run — see *Did it survive a second data draw?* below. The weight sweep in the report is sensitivity, not selection: 0.4-0.6 all land within 0.0006 of 0.5, and the curve's maximum (0.9345 at a TF-IDF weight of 0.6) is +0.0003, smaller than the seed spread — not adopted.

### Did it survive a second data draw?

Banking77 has one official test set, so this cannot add unseen test data. It can re-draw the rows the models trained and validated on (`split_seed` 43 instead of 42) and choose the blend weight the way a new dataset would force you to — on validation, then score test once. That run was configured with its question and pass rule before it started ([`configs/banking77_split43.yaml`](configs/banking77_split43.yaml)); its artifacts are in [`reports/split43/`](reports/split43/) and nothing above changed.

- **The blend replicated.** 0.9358 ± 0.0025 against `distilbert_cw` 0.9233 ± 0.0027: +0.0125, won on 3 of 3 seeds (+0.0116 / +0.0079 / +0.0180), seed-0 paired bootstrap +0.0116 with a 95% CI of [+0.0061, +0.0176]. The weight sweep peaks exactly at the pre-registered 0.5 on this draw.
- **The class weights did not.** `distilbert` 0.9233 ± 0.0020 against `distilbert_cw` 0.9233 ± 0.0027 — +0.0000, with per-seed differences of +0.0030 / +0.0004 / −0.0034 and ECE moving the wrong way (0.0219 → 0.0251). Against the split-42 per-seed gains (+0.0111 / +0.0009 / +0.0007), the honest reading is that the +0.0042 was the seed where the unweighted model was worst. The published row stays — it was a test-split win under a rule fixed in advance, and a different *training* draw does not retroactively fail that rule — but the weighting is close to a no-op and the blend is the lever that was real.
- **The hand-picked weight is worth about 0.006.** Validation never picked 0.5 (it picked 0.15 / 0.35 / 0.35), and those weights score 0.9298 ± 0.0021 on test, 0.0060 below the fixed 0.5 — larger than the seed spread. The pre-registered corroboration rule still passed, because the validation-chosen blend also beats `distilbert_cw` (0.9298 vs 0.9233, 3 of 3 seeds). Both are true: the blend generalises, the specific 0.9341 does not fully.
- **The calibration story inverted.** Here TF-IDF is the best-calibrated member (ECE 0.0148) and the blend is the worst (0.0397), so this is not inherited over-confidence: the blend's mean top probability is 0.8970 against an accuracy of 0.9358, so it is *under*-confident. The recommendation is unchanged, but the fix would be temperature scaling with T < 1 rather than T > 1.

The TF-IDF std is exactly 0 because lbfgs logistic regression is convex and deterministic, and the split is fixed, so the seed changes nothing. Its uncertainty is measured with the test-set bootstrap instead.

C selection on val (macro-F1): 1 → 0.906, 2 → 0.916, 5 → 0.918, 10 → 0.920, **20 → 0.922**, 50 → 0.917, 100 → 0.911, 200 → 0.907. The first grid stopped at 20, so I widened it to confirm that 20 is an interior optimum.

Training note: both DistilBERT rows stop at the 5-epoch ceiling (seeds 1 and 2, and all three weighted seeds, pick epoch 5; the control's seed 0 peaks at 4), so 5 epochs is a ceiling rather than a plateau. That was measured, not assumed: an 8-epoch run of the unweighted recipe reached 0.9242 ± 0.0067 (+0.0028, inside the seed spread) and was **less** calibrated (ECE 0.0234 → 0.0287), so it was reverted and the config stays at 5 epochs ([`docs/ACCURACY_SWEEP.md` §04](../docs/ACCURACY_SWEEP.md)). The weights change the shape of the curve — epoch-1 validation macro-F1 is about 0.77 against 0.70 — but not its endpoint (0.9205 vs 0.9214 at epoch 5), which is worth knowing: the test-set gain is not visible in the validation curve that early stopping follows.

Latency, 256 test texts. The Kaggle rows ran on 4 logical Xeon cores at 2.0 GHz; the laptop rows ran on 16 logical cores. Compare within one machine only.

| model | machine | device | batch | ms/text | batch p95 ms | texts/s |
|---|---|---|---|---|---|---|
| tfidf_lr | laptop | cpu | 1 | 2.29 | 3.03 | 436 |
| tfidf_lr | laptop | cpu | 32 | 0.24 | 9.12 | 4,159 |
| tfidf_lr | Kaggle | cpu | 1 | 9.42 | 10.30 | 106 |
| tfidf_lr | Kaggle | cpu | 32 | 0.43 | 15.04 | 2,343 |
| distilbert_cw | Kaggle | cpu | 1 | 30.33 | 37.27 | 33 |
| distilbert_cw | Kaggle | cpu | 32 | 12.81 | 662.41 | 78 |
| distilbert_cw | Kaggle | T4 | 1 | 5.84 | 6.80 | 171 |
| distilbert_cw | Kaggle | T4 | 32 | 0.35 | 15.11 | 2,826 |

On the same 4-core CPU, `distilbert_cw` is about 3.2× slower than TF-IDF per single request (30.3 vs 9.4 ms) and 30× slower in batches of 32 (78 vs 2,343 texts/s). On a T4 it is faster than TF-IDF on the CPU. The unweighted control measured 30.48 / 14.11 / 6.28 / 0.41 ms on the same four cells: the weighting is free at inference, and the gap between the two DistilBERT rows is measurement noise.

**Recommendation:** if the objective is accuracy and the confidence score is not load-bearing, ship the 50/50 blend — 0.934 macro-F1, 5.8 ms per request on a T4 and about 40 ms on a 4-core CPU. If the score decides when to hand a message to a human, ship `distilbert_cw` on its own: it gives up 0.9 macro-F1 points to the blend but its confidences mean something (ECE 0.021 vs 0.057). CPU-only, one message at a time, either model is fast enough for a chat interface; a service that must score thousands of messages per second per core should keep TF-IDF and accept 0.913.

## Error analysis

Seed 0 tables: [`reports/kaggle_t4/error_analysis.md`](reports/kaggle_t4/error_analysis.md) (both models) and [`reports/baselines_local/error_analysis.md`](reports/baselines_local/error_analysis.md) (TF-IDF only).

- **The two models make different mistakes.** On seed 0, 2,731 messages are right for both and 151 are wrong for both. 119 are right only for `distilbert_cw` and 79 only for TF-IDF. The disagreement (198 messages) is still much larger than the net gain (40), which suggests that an ensemble or a fallback between the two could help. I have not tested that. The weighting flipped the direction of that exchange: the unweighted model won it only 108-101.
- **The errors fall in families of near-duplicate intents.** For TF-IDF, the weakest intents are `balance_not_updated_after_bank_transfer` (F1 0.747), `top_up_failed` (0.759), `pending_transfer` (0.810), `card_not_working` (0.813) and `top_up_reverted` (0.825). The top confusions are pairs inside one family: `top_up_failed → top_up_reverted` (5), `balance_not_updated_after_bank_transfer → transfer_not_received_by_recipient` (5), `verify_my_identity → why_verify_identity` (4). Bag-of-words features see the same words in both members of a pair. `distilbert_cw` fails on the same families from the other side: `why_verify_identity → verify_my_identity` (8), `declined_transfer → declined_card_payment` (6), `card_arrival → card_delivery_estimate` (5), `get_disposable_virtual_card → getting_virtual_card` (5), `verify_my_identity → why_verify_identity` (5).
- **The transformer fixes some families; the weighting moves them a little further.** Averaged over seeds, `distilbert_cw` improves on the unweighted control on `top_up_failed` (0.873 → 0.881), `card_not_working` (0.895 → 0.921), `balance_not_updated_after_bank_transfer` (0.791 → 0.821) and `card_payment_not_recognised` (0.866 → 0.889), and loses a little on `why_verify_identity` (0.814 → 0.804) and `compromised_card` (0.874 → 0.867). On all four of those families the weighted model's total step over TF-IDF is larger than the control's (`card_not_working` 0.813 → 0.921 against 0.895). TF-IDF still beats `distilbert_cw` on 23 of 77 intents (mean over seeds), mostly identity and card-payment pairs such as `why_verify_identity` (0.864 vs 0.804) and `compromised_card` (0.900 vs 0.867).
- **Where the weighting's gain comes from.** The mechanism predicts rare intents, and on this data it mostly delivers that: split the 77 intents into quartiles by training rows and the mean per-intent F1 gain over the control is +0.009 in the rarest quartile (35-111 rows) against +0.002 to +0.004 in the other three, with a correlation of −0.37 between log training count and gain. It is not a clean rare-class story — 24 intents get worse and 5 are unchanged — which is why the headline is a mean rather than a rare-class claim.
- **Some errors are label ambiguity.** Examples of `distilbert_cw` misses: "How much does it cost in fees to use your card?" (labelled `order_physical_card`, predicted `card_payment_fee_charged`, 0.91 confidence) and "I would like to know why my payment is still pending, can you help?" (`pending_transfer`, predicted `pending_card_payment`, 0.98). In the first case the prediction looks more correct than the label.
- **Synonyms with no shared words fail for TF-IDF.** For example, "My non-physical card will not work" is predicted as `card_not_working` with confidence 0.93 instead of `virtual_card_not_working`, because "non-physical" shares no n-grams with "virtual".
- **Length:** accuracy is about flat for `distilbert_cw` (0.893-0.934). Macro-F1 in the 1-5 word bucket (278 messages) is 0.775 for TF-IDF, 0.816 for the control and 0.850 for `distilbert_cw`, so short messages are where both transformer rows help most. The longest bucket goes the other way (>25 words, 140 messages: 0.893 accuracy against 0.929 for TF-IDF), so the weighting is not uniformly better; that bucket is small and spread over many intents, so its per-class F1 is noisy.
- **Calibration:** TF-IDF ECE is 0.063 and many of its errors have low confidence (0.15-0.60), which is what the `--threshold` hand-off in `predict.py` relies on. `distilbert_cw`'s ECE is 0.021, but confident errors still exist (0.91 and 0.98 above), so the threshold does not catch every error.
- **Test/train overlap:** 7 test texts are exact (case-insensitive) duplicates of a train text. That is too few to change the scores.

## Limitations

- **Closed set.** Every message gets one of 77 intents, including messages that fit none of them. The `--threshold` option in `predict.py` is a simple fallback, not a real out-of-scope detector.
- **One domain, one language.** The messages are English and cover only banking, written by crowd workers. Real customer messages are messier and change over time.
- **Overlapping intents.** Some labels are close to each other by design (for example `pending_card_payment` vs `card_payment_not_recognised`), so part of the remaining error is label ambiguity rather than model error.
- **One split.** The seeds vary the model initialisation and data order, not the split, so the ± values understate the variance across different data.
- **The weighting's +0.004 is a 3-seed mean.** The paired row-level CI covers the test sample, not the seed draw, and the per-seed gains (+0.0111 / +0.0009 / +0.0007) show one seed doing most of the work. Read "class weighting is worth 0.4 macro-F1 points" as a statement about this data, not a general rule.
- **The blend is a combination, not a model, measured once.** Its gain is a test-split result on the same single split, suggested by that split's error analysis, and its probabilities are the least calibrated of the three options. Treat 0.934 as the ceiling this data supports, not as an estimate for new data.

## Licences and ethics

- Banking77 data: CC BY 4.0 (attribute Casanueva et al., 2020). `distilbert-base-uncased`: Apache-2.0. Code: MIT.
- A wrong route only delays a customer, but a confident wrong route on an urgent intent (`lost_or_stolen_card`, `compromised_card`) costs more. The predict script's threshold and the per-class table in the model card are there for this.
- Production text would contain names, card numbers and addresses. Mask PII before logging or retraining, and do not store raw messages longer than needed.
