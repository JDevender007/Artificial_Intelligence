# Model card — `credit-risk-mlops` scoring service

This service is the production shape of the P1 credit-default model: a calibrated LightGBM classifier
behind a typed FastAPI API, exported by a DVC pipeline through an MLflow promotion gate, with Prometheus
metrics, a prediction log for drift monitoring, and a Docker image that CI load-tests.

> **Not for real lending decisions.** The model was trained on 2005 Taiwanese cardholders. It exists to
> demonstrate the engineering. The score flags clients for *human-reviewed* referral; it never declines
> anyone automatically.

Every number below is copied from the committed run (`reports/metrics.json`, `reports/results.md`,
`models/metadata.json`) — 3 training seeds, 6,000-row held-out test set, local CPU.

## What is served

| | |
|---|---|
| Component | `credops.api.Service`: LightGBM (seed 0) wrapped in 5-fold isotonic calibration, exported as joblib |
| Model version | `lgbm-25ce825-202611221646` (MLflow `credit-default` v1, alias `champion`) |
| Champion test metrics (seed 0) | PR-AUC 0.5554, ROC-AUC 0.7747, Brier 0.1355, ECE 0.0072, F1 0.5404 |
| Operating threshold | **0.2837** — F1-optimal threshold chosen out-of-fold on training data only; `flag = probability >= threshold` routes to a human reviewer |
| Inputs | 19 numeric fields (`LIMIT_BAL`, `PAY_1..6`, `BILL_AMT1..6`, `PAY_AMT1..6`), range-validated; unknown fields 422 |
| Artifact | `models/` (joblib + `metadata.json` + reference scores), produced by `dvc repro` / `credops.pipeline train`, **not committed** (`*.joblib` gitignored) and baked into the Docker image at build time |
| Latency (measured) | p95 740 ms at 20 concurrent users on one laptop process (715 requests, 0 failures); 490 ms in the 2-worker container at 49 req/s |
| Logging | structured JSON per request (method/path/status/duration) + a JSONL prediction log (inputs, probability, latency) that feeds the drift monitor |

Endpoints: `GET /health` (liveness), `GET /ready` (503 with the reason until the model loads),
`GET /model` and `GET /model-info` (same payload: version, kind, threshold, test metrics, features),
`POST /predict` (one row), `POST /predict/batch` (1–1,000 rows), `GET /metrics` (Prometheus).
`/health` answers even when no model is present — a missing artifact shows up as "not ready", not as a
dead container.

### Promotion gate (how the champion was chosen)

The candidate (LightGBM + isotonic) replaces the logistic baseline only if **both** hold
(`params.yaml: gate`): PR-AUC margin > 1 × its seed std, and ECE ≤ 0.03. Measured: margin 0.0574 >
0.0025 and ECE 0.0089 ≤ 0.03, so the candidate was promoted; the served seed-0 model is the export.

## Measured results (3 seeds, held-out test)

| model | PR-AUC | ROC-AUC | Brier | ECE | F1 | threshold |
|---|---|---|---|---|---|---|
| logistic regression (baseline) | 0.4977 ± 0.0000 | 0.7387 ± 0.0000 | 0.1435 ± 0.0000 | 0.0147 ± 0.0000 | 0.5115 ± 0.0027 | 0.270 ± 0.014 |
| **LightGBM + isotonic (served)** | **0.5551 ± 0.0025** | **0.7750 ± 0.0003** | **0.1355 ± 0.0001** | **0.0089 ± 0.0025** | **0.5399 ± 0.0004** | 0.278 ± 0.008 |

The logreg PR-AUC std is 0 because lbfgs is deterministic — the seed only moves the out-of-fold
threshold. Thresholds here are operating points for a referral queue, *not* confidence cutoffs: the API
always returns the calibrated probability, and `flag` is a routing decision for a human.

## Monitoring: what the drift drills found

`dvc repro` runs three synthetic scenarios on the held-out set (PSI > 0.25 and KS p < 0.01 per column;
dataset alert if >20% of columns drift):

| scenario | alert | drifted cols | score PSI | PR-AUC | ECE |
|---|---|---|---|---|---|
| none (bootstrap) | no | 0/19 | 0.001 | 0.5647 | 0.0125 |
| limit_cut (−30% limits) | no | 1/19 | 0.043 | 0.5569 | 0.0160 |
| recession (+1 month late for 30%, bills +25%, +17pt defaults) | **no** | 0/19 | 0.127 | 0.5772 | **0.1420** |

**The input-drift monitor does not catch the scenario that matters.** A 30% limit cut is a large
covariate shift (PSI 0.52) the model barely notices, while the recession scenario barely moves any
input (top PSI 0.10) yet nearly doubles the true default rate — ranking survives, calibration collapses
(mean predicted 0.263 vs actual 0.403). Only score PSI (0.127) twitches. The thresholds were *not*
retuned to make the drills light up; the negative result is the finding. A real deployment needs a
score-PSI alert above 0.1, label-delayed ECE on matured cohorts (defaults are known a month late), and
a recalibration path. The monitor (`credops.monitor`) exits 1 on alert so cron/CI can page.

## Limits, ethics, privacy

- **Fair lending.** `SEX`, `EDUCATION`, `MARRIAGE` and `AGE` are excluded from the model inputs *and*
  from the API schema — they are never received or logged. Proxies remain possible (limits and bills
  correlates); a real lender would need a disparate-impact audit on held-out protected labels plus
  adverse-action reason codes. This demo performs neither.
- **2005 Taiwan data (CC BY 4.0, Yeh 2009).** Shift to any current population is unknown — that is
  precisely what the drift section measures. Not for real lending decisions.
- **Human in the loop.** The score flags a referral queue; a reviewer decides. There is no automated
  decline path in this service.
- **Privacy.** The prediction log stores model inputs (by design, for drift monitoring). In production:
  pseudonymise IDs, set retention, restrict access. Application logs carry no applicant fields.
- **Pickle risk.** The served model is joblib/pickle: load only artifacts you built, from pins matching
  `requirements-serve.txt`. MLflow reloads use skops with an explicit trusted-types list.
- **Cost.** Throughput measured at ~98k single-row predictions/core-hour, so ~10.2 core-hours per
  million predictions; cost = 10.2 × (provider price per core-hour) — no cloud price asserted
  (`reports/cost.md`).

## Intended use

A reference MLOps stack — DVC pipeline, MLflow registry + promotion gate, typed serving API, measured
load/cost, drift drills — around a deliberately ordinary tabular model. Reuse the plumbing, not the
weights: retrain on your own applicants, re-run the gate, and audit fairness before showing a score to
anyone.

## Reproduction

```bash
dvc repro                                      # prepare -> train -> drift (real UCI data, CC BY 4.0)
python -m credops.pipeline train --params configs/smoke.yaml   # 1 seed, no MLflow (what CI runs)
uvicorn credops.api:app --port 8000            # MODEL_DIR=models, PREDICTION_LOG=logs/predictions.jsonl
docker build -t credops . && docker run -p 8000:8000 credops
python -m pytest -q                            # 18 tests on synthetic data, no download
```

The README's Results section carries the load-test tables and the full drift analysis this card
summarises; `reports/` holds the raw Locust output, `docker stats` samples, and the cost derivation.
