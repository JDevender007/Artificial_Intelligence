# Model card — credit-default (P01)

Last updated 2026-12-13. This card describes **the artifact the service serves**, not the
best number the project has produced. The two are different on purpose and both are given.

## Model details

| | |
|---|---|
| Task | P(default payment next month) from a credit-card account's six months of statements |
| Served artifact | `artifacts/model.joblib` — one LightGBM classifier (400 trees, lr 0.05, 31 leaves) behind the project's feature-engineering + preprocessing pipeline |
| Calibration | isotonic map fitted on 5-fold out-of-fold training scores, stored beside the pipeline |
| Decision threshold | chosen to maximise F1 on those out-of-fold scores; it travels inside the artifact and is returned with every prediction |
| Export command | `python scripts/export_model.py` (config `configs/serve.yaml`) |
| Owner / contact | repository owner (`JDevender007`); no on-call rotation — this is a portfolio service |
| Licence | code MIT; model weights are a derivative of a CC BY 4.0 dataset (attribution required) |

The served model is a **fixed-hyper-parameter refit**, not the tuned model behind the
published headline. The Optuna study that produced the headline lives in a gitignored
SQLite file, so its configurations are not in the repository and cannot be exported. That is
a real gap, and the service is measured on its own terms instead of inheriting the headline.

## Intended use

* Deciding whether a credit-card application is **routed to a human reviewer** or approved
  automatically, with the threshold set so that borderline accounts go to a person.
* Demonstrating the full path from tabular modelling to a versioned, tested HTTP service.
* Offline analysis of which features drive default risk (the SHAP artifacts in `reports/`).

## Out of scope — do not use it for

* **Any real credit decision.** The training data is a 2005 Taiwanese credit-card portfolio;
  the relationship between repayment status and default has changed since, and the sample
  is not representative of any current population. No adverse-action notice, no appeal path.
* **Pricing, limit assignment or collections prioritisation.** The model outputs a
  one-month default probability, not expected loss or customer value.
* **Populations outside the training distribution** — other countries, products other than
  unsecured cards, or accounts with fewer than six months of history.
* **Fair-lending compliance.** The demographic audit below finds large group gaps; see
  *Fairness* before treating any output as defensible.

## Training data

* UCI *Default of Credit Card Clients* (dataset 350), Yeh 2009, 30,000 rows, 23 features,
  positive rate 0.2212, licence CC BY 4.0. SHA-256 of the downloaded file is recorded in
  `artifacts/metrics.json` and `reports/data_summary.json`.
* Split: stratified 80/20 with `split_seed=42` → 24,000 train / 6,000 test. The test rows are
  the same ones the published report used.
* Protected attributes (SEX, EDUCATION, MARRIAGE, AGE) are **dropped before the model sees
  them** and are used only for the post-hoc audit. The API additionally refuses requests that
  contain them (`extra="forbid"`), so a client cannot reintroduce them by accident.

## Metrics

All figures below were measured, not estimated. The two columns answer different questions.

| | published headline (`reports/results.md`) | served artifact (`artifacts/metrics.json`) |
|---|---|---|
| model | xgboost_tuned_calibrated, mean ± std over 3 seeds | one LightGBM refit, seed 0 |
| PR-AUC | **0.5571 ± 0.0011** | **0.5369** |
| ROC-AUC | 0.7793 ± 0.0009 | 0.7674 |
| F1 / precision / recall at the threshold | 0.5466 / 0.5392 / 0.5544 | 0.5403 / 0.5176 / 0.5652 |
| Brier | 0.1346 ± 0.0000 | 0.1365 |
| ECE (15 bins) | 0.0151 ± 0.0035 | **0.0120** |
| decision threshold | 0.29797 (OOF F1) | 0.3000 (OOF F1) |
| baseline for context | tuned logistic 0.4957 ± 0.0003 | — |

The served artifact is **0.020 PR-AUC below the headline**. Two differences explain it and
both are visible in the repo: the headline is Optuna-tuned and averages five calibration-fold
models, while the artifact is a single fixed-parameter refit. Calibration is *not* worse —
ECE is 0.0120 against 0.0151 — so the gap is discrimination, not probability scale.

Reading the numbers: at 5,000 applications this model would flag roughly 20% as
"review" at the threshold, of which about half would actually default. It is a routing
signal, not a verdict.

## Fairness audit

Group gaps on the test set at the model's threshold (`reports/fairness_gaps.csv`). These are
**outcome gaps after removing the protected attributes**, i.e. proxies in the remaining
features carry them:

| attribute | TPR gap | FPR gap | selection-rate gap |
|---|---|---|---|
| sex | 0.0116 | 0.0222 | 0.0284 |
| age band | 0.0709 | 0.0306 | 0.0463 |
| education | **0.3838** | 0.1061 | 0.1905 |
| marriage | 0.2277 | 0.0344 | 0.0360 |

The education and marriage gaps are large enough that this model would fail a fair-lending
review as-is. Nothing in this repository mitigates them: no reweighting, no equalised-odds
post-processing, no per-group thresholds. The honest statement is that the model **should
not** be used on people until those gaps are addressed and re-audited, which is why
"intended use" above is limited to routing inside a demonstration.

## Limitations

* One dataset from 2005, one country, one product; no temporal validation, so no claim that
  the model survives a regime change.
* 15 test rows are exact duplicates of training rows (reported in
  `reports/leakage_report.json`); small enough not to move the metrics, disclosed anyway.
* The served artifact cannot be rebuilt to the headline configuration from the repository —
  see the note at the top.
* Per-request SHAP is not served: an explanation endpoint would add hundreds of milliseconds
  and a dependency to the hot path. Explanations are batch artifacts in `reports/figures/`.
* No drift detection is wired in; the runbook says which column to watch and what to do.

## Ethical considerations

A credit-default model is a high-stakes classifier: a false "approve" costs the lender money,
a false "review" costs the applicant time and can read as suspicion. That asymmetry is why
the threshold is chosen for recall-leaning F1 and why every response carries both the
probability and the threshold, so a human can override a decision without re-running the
model. Data is de-identified by the source; no personal data is stored by the service, and
request logs contain no feature values — only counts and timings.

## Maintenance

* Retrain: `python scripts/export_model.py` (needs `data/raw`, downloads once).
* The artifact records the git SHA, dataset SHA-256 and library versions it was built with;
  `/model` returns them, and `load_artifact` warns when the running scikit-learn's
  major.minor differs from the one that pickled the artifact.
* No automatic retraining. A model refresh is a deliberate, reviewed change.
