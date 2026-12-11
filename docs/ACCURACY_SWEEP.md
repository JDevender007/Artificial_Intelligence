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
| 01 credit-risk-scoring | Optuna `n_trials` 50 → 120 for all three tuned models | PR-AUC | **0.5628 ± 0.0018** lightgbm_tuned | 0.5613 ± 0.0002 | no change; CV rose, test fell — reverted |
| 04 intent-routing | DistilBERT 5 → 8 epochs (patience 2) | accuracy | **0.9214 ± 0.0063** | 0.9242 ± 0.0067 | reverted, +0.0028 is inside the seed spread |
| 05 load-forecasting | none — re-run only | MAE (kW) | **0.4369** transformer | 0.4345 ± 0.0050 | no change; delta inside seed noise |
| 10 rl-inventory-control | none — re-run only | final profit | **2,326.2 ± 5.2** PPO | 2,324.6 ± 6.4 | no change; conclusions reproduce, point estimates do not |
| 11 credit-risk-mlops | LightGBM 400×0.03/31 → 900×0.015/63, `colsample` 0.8→0.7, `reg_lambda` 1→2 | PR-AUC | **0.5551 ± 0.0025** | 0.5477 ± 0.0010 | reverted, worse by 0.0074 |

## Notes

### 01 — 140 extra Optuna trials bought CV points that did not transfer

The committed config asks Optuna for 50 trials per tuned model; this attempted
120 (logreg, xgboost and lightgbm, same search spaces, all three seeds).

| model | metric | committed (50 trials) | attempt (120 trials) |
|---|---|---|---|
| lightgbm_tuned | CV PR-AUC | 0.5637 ± 0.0011 | **0.5639 ± 0.0014** |
| lightgbm_tuned | **test PR-AUC** | **0.5628 ± 0.0018** | 0.5613 ± 0.0002 |
| xgboost_tuned | CV PR-AUC | 0.5637 ± 0.0007 | **0.5641 ± 0.0010** |
| xgboost_tuned | **test PR-AUC** | **0.5578 ± 0.0004** | 0.5577 ± 0.0009 |
| xgboost_tuned_calibrated | test PR-AUC | 0.5571 ± 0.0011 | 0.5577 ± 0.0017 |

That table is the whole finding: **out-of-fold CV went up on both GBDTs while
test went down or flat.** More trials means a more thoroughly selected
hyperparameter set, and the extra selection pressure is spent on the CV folds —
which are, after all, the thing being optimised. A 24k-row train split with
5-fold CV is a small enough sample that 120 trials can fit its noise.

The per-seed detail makes the same point. Under 50 trials lightgbm's three test
scores spread ±0.0018; under 120 they collapse to 0.5611 / 0.5614 / 0.5614 —
*more consistent and consistently lower*. The tuner found a configuration that is
reliably a little worse on unseen data, which is what a too-wide search looks
like from the outside.

Reverted to `n_trials: 50`, so the config matches the published table again. The
control is `logreg_tuned`, whose test PR-AUC is `0.4957 ± 0.0003` in both runs,
identical to every reported decimal — the extra trials converged on the same
logistic configuration, which confirms the data, the split and the CV folds are
unchanged. Only the tree models moved, and only because their search spaces have
room to be over-searched.

### 04 — two extra epochs moved accuracy by less than one standard deviation

| | accuracy | macro-F1 | ECE |
|---|---|---|---|
| 5 epochs (committed) | 0.9214 ± 0.0063 | 0.9213 ± 0.0063 | **0.0234 ± 0.0052** |
| 8 epochs (attempt) | 0.9242 ± 0.0067 | 0.9242 ± 0.0066 | 0.0287 ± 0.0085 |

+0.0028 accuracy against a seed spread of ±0.0067 — a third of a standard
deviation, so there is no evidence behind it. The interesting part is the
direction of the other column: the longer schedule made the model **less
calibrated** (ECE 0.0234 → 0.0287), which is the usual signature of a head that
has been pushed further past the point where its confidence was honest.

Reverted to 5 epochs, so the config matches the published table again. The
`tfidf_lr` baseline reproduced exactly (`0.9123376623376623` in both runs), which
is the control proving the split and the tokeniser are unchanged.

### 02 — the first attempt did produce results; the download was truncated

Worth recording because the diagnosis was wrong at first. The run came back
`KernelWorkerStatus.COMPLETE` and the first `kaggle kernels output` returned
6 MB containing only the `git clone`, which looked like a silent notebook
failure. A second, complete download was 462 MB and contained a real
`outputs/abl_no_aug/results.md` with three seeds of CNN accuracy — so the run
had worked.

What actually happened is that the notebook left `/kaggle/working/data`
(the CIFAR-10 and MNIST archives, ~340 MB) and every `.pt` checkpoint in place,
and only the last-written result folders came back. Fixes, both in the notebook:
every command now tees to `/kaggle/working/logs/`, and the final cell deletes
`data/` and `checkpoints/` before zipping so the captured output is results only.

### 05 — reproduced exactly where it can be, and no lever was worth pulling

This one was run unchanged on purpose. The project's job is to show that a
Transformer beats a seasonal naive on a walk-forward backtest, and the four
ablations already in the repo had established that the neural models sit at
SARIMA parity — there was no capacity lever left to pull that the ablations had
not already pulled.

The re-run is a reproducibility check, and it lands where it should:

| model | committed | re-run |
|---|---|---|
| seasonal_naive | 0.5541 | 0.5541 |
| weekly_naive | 0.5549 | 0.5549 |
| ets | 0.5794 | 0.5794 |
| sarima | 0.4462 | 0.4462 |
| lstm | 0.4382 ± 0.0033 | 0.4375 ± 0.0025 |
| transformer | 0.4369 | 0.4345 ± 0.0050 |

The four deterministic models reproduce to all four reported decimals — the data
split, the fold grid and the MASE scale are therefore identical. The two neural
models move by −0.0024 and −0.0007 MAE, both well inside their own seed spread,
which is what a different machine and a different BLAS should produce.

One honest oddity: the committed Transformer row reads `± 0.0000`, and the
per-seed file shows why — 0.436917, 0.436937, 0.436987, a spread of 7·10⁻⁵. Seed
insensitivity that extreme did not repeat locally (0.4306 / 0.4328 / 0.4401), so
the committed `± 0.0000` should be read as "this run happened to converge to the
same place three times", not as "the model has no variance".

### 10 — conclusions reproduce, point estimates do not

Run unchanged, because the earlier ablations had already established there is no
lever: PPO arrives at the well-tuned `(s,S)` heuristic and stops there. The
re-run is a reproducibility check, and it separates cleanly into two halves.

**The deterministic half is exact.** All three tuned heuristics reproduced their
hyperparameters *and* their scores to the decimal:

| heuristic | tuned params | committed | re-run |
|---|---|---|---|
| base_stock | `{'S': 50}` | 1,768.0 | 1,768.0 |
| sS | `{'s': 38, 'S': 70}` | 2,262.0 | 2,262.0 |
| dow_sS | `{'q': 0.8, 'batch': 35}` | 2,331.1 | 2,331.1 |

**The neural half is not.** Same seeds, same 150k steps, different machine:

| method | committed | re-run |
|---|---|---|
| sb3_ppo (Inventory) | 2,326.2 ± 5.2 | 2,324.6 ± 6.4 |
| dqn (Inventory) | 2,209.1 ± 102.6 | 2,138.1 ± 146.9 |
| dqn_notarget (Inventory) | −2,346.1 ± 814.7 | −2,710.5 ± 997.8 |
| sb3_ppo (CartPole) | 500.0 ± 0.0 | 424.6 ± 168.7 |
| dqn (CartPole) | 163.3 ± 93.2 | 367.7 ± 159.1 |

CartPole PPO is the loud one: a perfect 500.0 on all five seeds became
424.6 ± 168.7 (still 5/5 solved). A policy-gradient run is a chaotic function of
float rounding, and a different CPU and BLAS is enough to move it. The published
headline stays on the committed run.

What survives unchanged is every claim the project actually makes: PPO lands at
the tuned heuristic rather than above it (2,324.6 vs 2,331.1, paired bootstrap
−6.5 [−18.2, +5.8], P(diff ≤ 0) = 0.85 — a tie), `dqn_notarget` collapses, and
from-scratch DQN is worse than SB3's. Those are the results worth reporting, and
they are stable to the hardware.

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
