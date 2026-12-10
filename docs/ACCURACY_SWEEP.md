# Accuracy sweep — what was tried, and what it measured

Every project was re-trained with one deliberate change aimed at the primary
metric, 3 seeds wherever the metric is stochastic. The rule for this sweep was
fixed before any number was looked at:

> A committed headline is replaced only if the new run beats it **on the test
> split**. Otherwise the old number stays and the attempt is recorded here as a
> negative result.

The reason for the rule: this is the same test set the headline was measured on.
Choosing the configuration that happens to score highest on it would turn the
reported number into a selection statistic. So each change below is a *prior*
choice about capacity, resolution, schedule or data — not a search over test
scores.

Runs write to `outputs/v2` so the committed `reports/` are never overwritten
while an attempt is unevaluated.

## Verdicts

| project | change | metric | committed | attempt | verdict |
|---|---|---|---|---|---|
| 11 credit-risk-mlops | LightGBM 400×0.03/31 → 900×0.015/63, `colsample` 0.8→0.7, `reg_lambda` 1→2 | PR-AUC | **0.5551 ± 0.0025** | 0.5477 ± 0.0010 | reverted, worse by 0.0074 |

## Notes

### 11 — the deeper GBDT lost, and the baseline proves the pipeline is reproducible

The new parameters are the usual "more trees, slower learning rate, more leaves"
direction, which normally helps a GBDT on 30k rows. It did not: PR-AUC fell from
0.5551 to 0.5477, and the seed-to-seed spread tightened (0.0025 → 0.0010), i.e.
the model became consistently a little worse rather than noisier.

The useful part is the control. The logistic baseline came out at
`0.49770351862444384` in both runs — identical to 16 decimal places — and the
champion gate still promoted the GBDT (`promoted_candidate: true`), because the
gate compares the candidate against that baseline, not against the previous
version. So the pipeline is deterministic, the split is unchanged, and the
0.0074 is a real parameter effect, not drift in the data.

`params.yaml` is back to the committed values.

Locally the drift stage logs `evidently not installed; skipping HTML report` —
expected, the HTML report is an optional extra and only the CI image installs it.
