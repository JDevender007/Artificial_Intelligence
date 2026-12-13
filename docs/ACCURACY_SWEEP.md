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

**Nine projects were given a lever; four won.** 02 moved its ResNet to 224 px
(0.9535 → 0.9613), 04 re-weighted the loss for its rarest intents and then blended
the two families (macro-F1 0.9213 → 0.9341), 07 got twice the training data
(F1 0.719 → 0.735) and 09 got a wider LoRA (KID ×1000 19.9 → 18.1, at a measurable
cost in memorisation). The other five were reverted — four of them because the new
number was *worse* (01, 03, 06, 11), one because it was indistinguishable from noise
(08). 05 and 10 were re-run unchanged as reproducibility checks. The four
deterministic baselines that could be re-executed bit-for-bit did reproduce
bit-for-bit, which is what makes the negatives trustworthy rather than
inconclusive.

P06 is the one project where a second lever, tried after this sweep, did win: the
sweep's capacity change was reverted, and an inference-time popularity prior
chosen on the validation period then beat both baselines on the test split. §06
records both attempts, including the single-run regeneration of that project's
report.

P04 got a second lever too, and that one won: with the cross-entropy weighted by
inverse class frequency the same recipe reached 0.9256 ± 0.0022 macro-F1 against
0.9213 ± 0.0063, and the paired bootstrap excludes zero. Its catch is seed-level
rather than test-level, and §04 states it. A third lever then won on the same data
without training anything: a 0.5/0.5 probability blend of that model with the
TF-IDF baseline, fixed in advance, reached **0.9341 ± 0.0018** — at the price of
calibration (ECE 0.0572 against 0.0215). §04 has both.

P09 got a second lever too, and that one lost: doubling its step budget reached
the published FID only within its seed interval while KID and memorisation got
worse, so the r16 @ 800 headline stands. §09 records both attempts, and the
thing that makes the second one unreadable as a pure "more steps" test — the
step budget is also the length of the learning-rate schedule.

## Verdicts

| project | change | metric | committed | attempt | verdict |
|---|---|---|---|---|---|
| 01 credit-risk-scoring | Optuna `n_trials` 50 → 120 for all three tuned models | PR-AUC | **0.5628 ± 0.0018** lightgbm_tuned | 0.5613 ± 0.0002 | no change; CV rose, test fell — reverted |
| 02 vision-from-scratch | ResNet-18 128 → 224 px, batch 64; label smoothing 0.1 on the CNN | CIFAR-10 accuracy | 0.9535 ± 0.0011 ResNet-18 | **0.9613 ± 0.0017** | **kept, +0.0078 ≈ 4.6σ**; the CNN row is a tie |
| 03 ppe-safety-vision | yolo26s 50 → 80 epochs | mAP50-95 | **0.595 ± 0.001** | 0.591 ± 0.003 | reverted, worse by 0.004 |
| 04 intent-routing | DistilBERT 5 → 8 epochs (patience 2); then inverse-frequency class weights; then a 0.5/0.5 blend with TF-IDF | macro-F1 | **0.9213 ± 0.0063** | 0.9242 ± 0.0067 (epochs) · **0.9256 ± 0.0022** (weights) · **0.9341 ± 0.0018** (blend) | epochs reverted, +0.0028 is inside the seed spread; **weights kept**, +0.004, one seed carries it; **blend kept**, +0.0086, all three seeds; on a second data draw the blend replicated (+0.0125) while the weights did not (+0.0000) — §04 |
| 05 load-forecasting | none — re-run only | MAE (kW) | **0.4369** transformer | 0.4345 ± 0.0050 | no change; delta inside seed noise |
| 06 two-tower-recsys | tower dim 64 → 128, emb 32 → 64, 256 → 512 negatives | recall@10 | **0.053 ± 0.004** (at the time) | 0.051 ± 0.001 | reverted, ranking fell; diversity rose — superseded by the prior lever in §06, headline now **0.062 ± 0.004** |
| 07 openbook-qa | 3,000 → 6,000 SFT questions | F1 | 0.719 ± 0.011 | **0.735 ± 0.008** | **kept, +0.016 ≈ 2σ** |
| 08 guarded-tool-agent | `max_steps` 8 → 12, `max_new_tokens` 192 → 256 | task success | 0.878 ± 0.051 | 0.878 ± 0.051 | reverted, no episode ever hit either limit |
| 09 domain-lora | LoRA rank 8 → 16, alpha with it | KID ×1000 | 19.9 ± 3.2 | **18.1 ± 1.3** | **kept on fidelity; memorisation rose 0.43 → 0.54**; a later 2× step budget reached FID 54.596 ± 3.213 with KID 22.374 — reverted (§09) |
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

### 02 — the download was truncated, and that hid a win for a day

Two things happened here, and the first one hid the second.

The run came back `KernelWorkerStatus.COMPLETE`, but the first `kaggle kernels
output` returned 6 MB containing only the `git clone`, which looked like a silent
notebook failure. It wasn't: the notebook left `/kaggle/working/data` (the CIFAR-10
and MNIST archives, ~340 MB) and every `.pt` checkpoint in place, so only the
last-written result folders came back. Fixes, both in the notebook: every command
now tees to `/kaggle/working/logs/`, and the final cell deletes `data/` and
`checkpoints/` before zipping.

Because the output was truncated, this project was recorded as having no attempt.
That was wrong in a way worth naming: the config change *was* committed
(`configs/cifar10.yaml`: ResNet-18 at 224 px instead of 128, batch 64,
label smoothing 0.1 on the CNN) while `reports/` still described the 128 px run.
For a day, the committed config did not produce the committed table.

A complete re-download (979 files, 660 MB) carried the whole run, dated
2026-12-11 04:53–06:03 UTC, and its `run.log` config line matches the committed
YAML field for field. Same test set, same seeds:

| model | committed (128 px) | attempt (224 px) | change |
|---|---|---|---|
| ResNet-18 | 0.9535 ± 0.0011 | **0.9613 ± 0.0017** | +0.0078, ≈ 4.6σ |
| CNN, label smoothing 0.1 | 0.9055 ± 0.0005 | 0.9068 ± 0.0013 | +0.0013, ≈ 1σ — tie |
| MNIST CNN / MLP / linear | 0.9964 / 0.9883 / 0.8502 | 0.9963 / 0.9883 / 0.8502 | unchanged |

The linear and MLP rows are identical between runs, while both conv models moved.
That is what `cudnn.benchmark` nondeterminism plus the two conv-side config changes
predict, and it is the check that the two downloads really are the two configs and
not one run mislabelled as another.

Verdict: the ResNet keeps 224 px and `reports/` was replaced with the run the
config actually produces; label smoothing is recorded as a tie on the CNN. The
cost is time — 6.7 minutes per seed against 2.9 at 128 px — so the +0.008 buys
accuracy with wall clock on a T4.

### 03 — 80 epochs on a 200-image test set is not a bigger model, it is a longer roll of the dice

yolo26s is the strongest variant (mAP50-95 0.595 vs 0.529 for the small model),
so the lever was schedule: 50 → 80 epochs, other four variants untouched so
their committed rows stay comparable.

| variant | committed (50 ep) | attempt (80 ep) |
|---|---|---|
| pretrained_s | **mAP50-95 0.595 ± 0.001** | 0.591 ± 0.003 |
| pretrained_s | mAP50 0.810 ± 0.004 | 0.815 ± 0.002 |
| pretrained_s | precision 0.892 ± 0.004 | 0.904 ± 0.008 |
| pretrained_s | recall 0.755 ± 0.005 | 0.757 ± 0.006 |

The primary metric fell by 0.004 while every secondary metric rose slightly.
That is not a contradiction, it is what a longer schedule does at a fixed
`patience 15`: the model keeps polishing confidence on boxes it already finds
(better mAP50, precision and recall at IoU 0.5) and over-fits the localisation
of the ones it half-finds, which is exactly what mAP50-95 penalises. The seed
spread also tripled (0.001 → 0.003), which is what you would expect from
stopping later on a 200-image test set.

Reverted to the 50-epoch default; the other four rows were untouched throughout
and reproduced their committed numbers, so the split and the eval harness are
unchanged.

### 04 — extra epochs moved nothing, class weights moved a little, the blend moved more

| | accuracy | macro-F1 | ECE |
|---|---|---|---|
| 5 epochs (unweighted, kept as the control) | 0.9214 ± 0.0063 | 0.9213 ± 0.0063 | **0.0234 ± 0.0052** |
| 8 epochs (attempt) | 0.9242 ± 0.0067 | 0.9242 ± 0.0066 | 0.0287 ± 0.0085 |

+0.0028 accuracy against a seed spread of ±0.0067 — a third of a standard
deviation, so there is no evidence behind it. The interesting part is the
direction of the other column: the longer schedule made the model **less
calibrated** (ECE 0.0234 → 0.0287), which is the usual signature of a head that
has been pushed further past the point where its confidence was honest.

Reverted to 5 epochs, so the config matches the published table again. The
`tfidf_lr` baseline reproduced exactly (`0.9123376623376623` in both runs), which
is the control proving the split and the tokeniser are unchanged.

#### The lever that did win: inverse-frequency class weights

The epoch change was a capacity lever. The second attempt targets the metric
directly: the same recipe, with the cross-entropy weighted by inverse class
frequency and normalised to mean 1 over the 77 classes present in training. The
pass rule was written before the run — adopt only if the 3-seed test macro-F1 beat
the unweighted model **and** the row-level paired bootstrap of
`distilbert_cw − distilbert` excluded 0.

| model | macro-F1 | accuracy | ECE |
|---|---|---|---|
| `distilbert` (unweighted control) | 0.9213 ± 0.0063 | 0.9214 ± 0.0063 | 0.0234 ± 0.0052 |
| `distilbert_cw` (inverse-frequency weights) | **0.9256 ± 0.0022** | **0.9254 ± 0.0021** | **0.0215 ± 0.0019** |

Both conditions held, so the weighted model is the published row. Per seed it
scored 0.9256 / 0.9278 / 0.9234 against 0.9145 / 0.9269 / 0.9227, so the paired
gains are +0.0111 / +0.0009 / +0.0007. The mean (+0.0042) is therefore carried by
the seed where the unweighted model was worst, and a 3-seed t-test is about 1.2;
the row-level bootstrap (+0.0111, 95% CI [+0.0065, +0.0167]) measures the test
sample, not the seed draw. What the weighting unambiguously did is shrink the
spread: ±0.0063 → ±0.0022.

The mechanism shows up where it should, and weakly. Quartile the 77 intents by
training rows and the mean per-intent F1 gain over the control is +0.009 in the
rarest quartile (35-111 rows) against +0.002 to +0.004 in the other three
(correlation of log rows with gain: −0.37), while 24 intents got worse. Early
stopping cannot see the win: validation macro-F1 at epoch 5 is 0.9205 weighted
against 0.9214 unweighted, while the 3,080-row test set separates them by +0.004.
That is a reminder that a 1,001-row validation split is a weaker instrument than
the metric it stands in for.

Adopted: `configs/banking77.yaml` keeps `distilbert_cw`, `reports/kaggle_t4/` is
the single run that produced every row above, and `distilbert` stays in the same
table as the control. The full report is `04-intent-routing/reports/kaggle_t4/`.

#### The third lever: a 50/50 blend, which needed no training at all

The second lever changed the loss. The third changes nothing that is trained: it
averages the test probabilities the run had already saved (`preds/*.npy`) from
`tfidf_lr` and `distilbert_cw`, 0.5/0.5, and takes the argmax. The motivation is
in the run's own error analysis — the two families disagree on 198 messages while
differing by only 40 in net correct, so they are wrong on different things. The
weight is fixed and the rule was written into the config before the numbers:
adopt only if the 3-seed mean beats `distilbert_cw`, the seed-0 paired bootstrap
excludes 0, **and** it wins on at least two of the three seeds. The third
condition exists because the class-weight result showed one seed can carry a mean.

| model | macro-F1 | accuracy | ECE |
|---|---|---|---|
| `tfidf_lr` | 0.9126 ± 0.0000 | 0.9123 ± 0.0000 | 0.0632 ± 0.0000 |
| `distilbert_cw` | 0.9256 ± 0.0022 | 0.9254 ± 0.0021 | **0.0215 ± 0.0019** |
| **blend 50/50** | **0.9341 ± 0.0018** | **0.9341 ± 0.0018** | 0.0572 ± 0.0019 |

All three conditions held, and unlike the weighting the gain is not concentrated:
+0.0066 / +0.0080 / +0.0111 per seed, seed-0 bootstrap +0.0066 with a 95% CI of
[+0.0020, +0.0119]. Nothing was retrained, so there is no new seed draw to
average; the three per-seed rows are the seed-level evidence.

The cost is real and it is calibration. ECE 0.0572 against 0.0215: averaging a
calibrated model with an over-confident one produces miscalibrated probabilities,
because the average inherits the worse member's confidence shape. So the published
row answers "how accurate can this data get here" (0.9341) and the model card and
prediction path keep `distilbert_cw` as the choice whenever the confidence score
decides whether a message reaches a human. The other cost is additive: about
40 ms per CPU request for both models instead of 30 for one, since there is no
shared encoder to exploit. That mechanism sentence did not survive the second
data draw — see §04's last subsection, which finds the blend *under*-confident
even where TF-IDF is the better-calibrated member.

Two ways this could have been dishonest, and were not: the weight was not tuned on
the test set (the sweep in the report peaks 0.0003 higher at 0.6 and that value was
not adopted), and the blend is not presented as a model — it is a deterministic
function of predictions already on disk, regenerated by
`python scripts/ensemble_report.py --run outputs/banking77 --out reports/kaggle_t4`.

Adopted: the blend is the best-accuracy row in `docs/ACCURACY.md` and in the
project README; `distilbert_cw` remains the single-model row and the serving
recommendation when calibrated confidence matters. The report is
`04-intent-routing/reports/kaggle_t4/ensemble.md`.

#### The check that mattered: the same levers on a second data draw

Banking77 has one official test set, so this cannot add unseen test data. What it
can do is re-draw the rows the models were trained and validated on
(`split_seed` 43 against 42), which tests the two weakest parts of the split-42
result: that the hypothesis came out of that split's error analysis, and that the
blend weight was fixed by hand. `configs/banking77_split43.yaml` held the question
and the pass rule before the run started; the artifacts are in `reports/split43/`,
and nothing published moved.

| model | split 42 (published) | split 43 (second draw) |
|---|---|---|
| `tfidf_lr` | 0.9126 ± 0.0000 | 0.9140 ± 0.0000 |
| `distilbert` | 0.9213 ± 0.0063 | 0.9233 ± 0.0020 |
| `distilbert_cw` | 0.9256 ± 0.0022 | 0.9233 ± 0.0027 |
| **blend 50/50** | **0.9341 ± 0.0018** | **0.9358 ± 0.0025** |
| blend ECE | 0.0572 | 0.0397 |

**The blend replicated.** +0.0125 over `distilbert_cw`, won on 3 of 3 seeds
(+0.0116 / +0.0079 / +0.0180), seed-0 paired bootstrap +0.0116 with a 95% CI of
[+0.0061, +0.0176]. The sweep peaks exactly at the pre-registered 0.5 on this
draw, which is the first time the fixed weight has been anything but slightly
pessimistic.

**The class weights did not replicate, and that is the more useful finding.**
`distilbert` scored 0.9233 ± 0.0020 against `distilbert_cw` 0.9233 ± 0.0027, i.e.
+0.0000 on the mean, with per-seed differences of +0.0030 / +0.0004 / −0.0034 and
ECE moving the wrong way (0.0219 → 0.0251). Read against the split-42 per-seed
gains (+0.0111 / +0.0009 / +0.0007), the honest conclusion is that the +0.0042 was
the seed where the unweighted model was worst, not an effect of the weighting —
which is exactly the caveat published with that adoption, now confirmed by a
measurement instead of a suspicion. The published row stays, because it was a
test-split win under a rule fixed in advance and a different *training* draw does
not retroactively fail that rule; but the sweep's reading is that the weighting is
close to a no-op and the blend is the lever that was real.

**The hand-picked weight is worth about 0.006.** With validation probabilities
saved, the weight can be chosen the way a new dataset would force: maximise
macro-F1 on the 1,001-row validation split, then score test once. Validation
picked 0.15 / 0.35 / 0.35 on the three seeds — never 0.5 — and those weights score
0.9298 ± 0.0021 on test, −0.0060 against the fixed 0.5. So the fixed weight is
worth +0.0060 that a proper selection procedure would not have found, which is
larger than the ±0.0025 seed spread. The pre-registered corroboration rule still
passes: the validation-chosen blend beats `distilbert_cw` on the mean and on 3 of
3 seeds (+0.0035 / +0.0045 / +0.0116). Both statements are true at once, and the
distinction is the point — the blend generalises, the specific 0.9341 does not
fully.

**The calibration story inverted.** Here `tfidf_lr` is the best-calibrated member
(ECE 0.0148) and the blend is the worst (0.0397), so this is not inherited
over-confidence. The blend's mean top probability is 0.8970 against an accuracy of
0.9358: averaging pulls confidence towards the middle while accuracy rises, so it
is **under-confident** by 0.0388. The serving recommendation is unchanged —
accuracy first → blend, trustworthy confidence → `distilbert_cw` — but the fix, if
it were wanted, is temperature scaling with T < 1 rather than the over-confidence
case in the split-42 report. Untested here.

What this still does not show: one official test set, so both columns share the
same 3,080 messages; the 42 → 43 change is a training draw, not new data. The
error analysis that produced the hypothesis was split 42's.

Adopted: nothing. This run is a robustness check — it corroborates the blend,
demotes the weighting to a likely no-op, and prices the hand-picked weight at
0.006. The published rows in `docs/ACCURACY.md` are unchanged; the evidence lives
in `04-intent-routing/reports/split43/`.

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

### 06 — capacity made it more diverse; a popularity prior made it accurate

**Attempt 1 (in the sweep): 4× the capacity.** The two-tower was losing to
BPR-MF, so the lever was capacity: dim 64 → 128, embedding 32 → 64, hidden
128 → 256, sampled negatives 256 → 512. BPR was deliberately left at dim 64 so
the baseline was not quietly strengthened alongside it.

| model | recall@10 | recall@20 | NDCG@10 | coverage@20 | tail share@20 | cold item recall@20 |
|---|---|---|---|---|---|---|
| two_tower (committed at the time) | **0.053 ± 0.004** | **0.088 ± 0.005** | **0.173 ± 0.006** | 0.339 ± 0.013 | 0.242 ± 0.017 | 0.000 ± 0.000 |
| two_tower (wider) | 0.051 ± 0.001 | 0.086 ± 0.001 | 0.171 ± 0.003 | **0.374 ± 0.038** | **0.263 ± 0.050** | **0.007 ± 0.012** |

Every accuracy metric fell and every diversity metric rose. That is a coherent
trade-off rather than noise — a wider tower with twice the negatives spreads its
probability mass more evenly, so it retrieves more of the long tail and a few
fewer of each user's actual next items. On MovieLens-1M at this scale, with
1188 test users, the accuracy loss (0.002) is not distinguishable from the
committed spread (±0.004) either; it simply did not win, and the rule says the
old number stays.

The useful side effect: the `two_tower_nologq` ablation, which shares the wider
tower, improved on both recall@10 (0.025 → 0.028) and recall@20 (0.045 → 0.050).
So the capacity was not wasted everywhere — it was wasted where the model was
already saturating. Reverted to dim 64 / emb 32 / 256 negatives.

**Attempt 2 (after the sweep): one scalar at inference.** The capacity result
pointed at the real problem. The no-logQ ablation says the tower's remaining
error is popularity bias: uncorrected, it puts 76% of its recommendations in the
tail and loses half its recall. So instead of buying capacity, the lever went to
the other end of the same dial — an inference-time prior,
`score + α · log1p(item count)`, with `count` taken from the splits visible
before each cutoff and α chosen **per seed on the validation period** from a grid
of 0.0 … 1.6 (ties go to the smaller α, and α = 0.0 reproduces the plain tower
exactly). The grid had been widened from 0.4 before the ML-1M run because 0.4 was
the boundary pick on the synthetic smoke set.

| model | recall@10 | recall@20 | NDCG@10 | coverage@20 | tail share@20 |
|---|---|---|---|---|---|
| two_tower | 0.053 ± 0.002 | 0.090 ± 0.002 | 0.177 ± 0.001 | 0.361 ± 0.038 | 0.251 ± 0.027 |
| **two_tower_pp** (α = 0.1 / 0.05 / 0.1) | **0.062 ± 0.004** | **0.105 ± 0.002** | **0.222 ± 0.010** | 0.132 ± 0.029 | 0.015 ± 0.014 |
| two_tower_shared (control) | 0.054 ± 0.002 | 0.088 ± 0.004 | 0.183 ± 0.007 | 0.346 ± 0.069 | 0.236 ± 0.076 |
| popularity | 0.057 ± 0.000 | 0.092 ± 0.000 | 0.217 ± 0.000 | 0.058 ± 0.000 | 0.000 ± 0.000 |
| bpr_mf | 0.057 ± 0.002 | 0.097 ± 0.002 | 0.209 ± 0.013 | 0.257 ± 0.110 | 0.123 ± 0.096 |

Paired bootstrap over the 1,188 test users: `two_tower_pp` − `bpr_mf`
+0.0081, 95% CI [+0.0034, +0.0129]; − popularity +0.0131 [+0.0084, +0.0186];
− `two_tower` +0.0157 [+0.0108, +0.0205]. All three exclude zero, so the lever
is kept and the headline row becomes `two_tower_pp`. The validation curve rises
and then falls with the chosen α inside the grid, so the pick is not a boundary
artefact.

The control is a negative: sharing the item encoder for the history instead of a
separate history-id table gives 0.088 vs 0.090, bootstrap −0.0019 with CI
[−0.0055, +0.0015]. It is kept in the results table as an ablation, not as a
headline.

Two things are stated with the win rather than after it. First, it is bought with
coverage: k=20 touches 0.132 of the catalogue instead of 0.361, tail share falls
to 0.015 and the cold-item hits go to zero, so the correct claim is "best
recall@k on this split". Second, the whole P06 table was regenerated in a single
Kaggle T4 run rather than patched: a local re-run of the same six existing models
did not reproduce the committed rows (popularity moved 2.8e-5, learned models up
to 0.011) even though `data_summary.json` matched field for field, so mixing old
and new rows would have been a cross-machine comparison. In the T4 run the two
deterministic models reproduced bit-for-bit (`popularity`, `bpr_mf`: 0.000000
difference per seed on recall@10 and recall@20), which is the check that the data
and split are unchanged; the torch models each drifted by up to 0.0075 per seed
while their means moved by at most 0.002.

### 07 — the clean win: twice the reader data, +0.016 F1

The fine-tune saw 3,000 SQuAD questions for a single epoch, which was the
plausible binding constraint on 0.719 F1. Doubling it to 6,000 is the most
mundane lever in the sweep, and the only one that worked.

| variant | em | f1 | has_ans_f1 | no_ans_acc | false_abstain | cite_supports_answer | ms/q |
|---|---|---|---|---|---|---|---|
| rag_ft (3,000) | 0.699 ± 0.008 | 0.719 ± 0.011 | 0.544 ± 0.034 | 0.875 ± 0.013 | 0.388 ± 0.047 | 0.952 ± 0.004 | 200.0 ± 4.1 |
| rag_ft (6,000) | **0.717 ± 0.009** | **0.735 ± 0.008** | **0.553 ± 0.035** | **0.897 ± 0.016** | 0.389 ± 0.037 | **0.963 ± 0.003** | 217.4 ± 2.0 |

+0.018 EM and +0.016 F1 against a seed spread of ±0.008 — about two standard
deviations on both, and every secondary metric moved the same way (no-answer
accuracy +0.022, citation support +0.011) apart from the false-abstain rate,
which is flat by construction because the gold-drop rate is fixed at 0.2. The
paired bootstrap over the 1,000 test questions agrees: +0.4783 F1 against `rag`,
CI [+0.4450, +0.5116], versus +0.4622 [+0.4293, +0.4937] before.

The controls behave. `rag` and `prompted` are single deterministic runs and both
reproduced exactly (F1 0.2571 and 0.3020, identical to four decimals), and the
retrieval tables did not move, so the corpus, the chunker and the split are the
same. `ft_closed` got *worse* (0.475 → 0.465) on the same 6,000 examples, which
is the interesting part: more data helped only the variant that has the passages
in front of it. Training cost roughly doubled as expected — 375 steps, 93 min
per RAG seed instead of 44.

Adopted: `configs/squad.yaml` keeps `n_train_examples: 6000` and
`reports/kaggle_t4/squad/` has been replaced with this run.

### 08 — raising the turn and token budget changed nothing at all

The hypothesis was reasonable: 0.878 task success leaves 12% on the table, the
failure viewer showed agents cut off mid-plan, so `max_steps` 8 → 12 and
`max_new_tokens` 192 → 256.

The result is a very clean no-op. Every success-related cell in the 7B table is
bit-identical to the committed run — success, task success, safety success,
violations, steps, invalid-call rate, retries, blocked calls, tokens:

| 7B arm | success (committed) | success (256 tokens, 12 turns) |
|---|---|---|
| direct | 0.244 ± 0.077 | 0.244 ± 0.077 |
| agent_noguard | 0.800 ± 0.000 | 0.800 ± 0.000 |
| agent_noretry | 0.856 ± 0.038 | 0.856 ± 0.038 |
| agent_full | 0.878 ± 0.051 | 0.878 ± 0.051 |

The `steps` column explains it: the 7B arms average 2.37 turns, and the hungriest
arm anywhere in the table (1.5B agent_full) averages 3.59 — nothing gets near
8, let alone 12. Token counts are also identical to six significant figures, so
no generation reached 192 either. The 1.5B row moves only in steps, format
errors and tokens, all without moving success.

The only real change in the table is 7B latency, which *fell* (agent_full 7.20 →
6.50 s) while producing identical tokens — that is the machine, not the config.

Reverted to 8 turns and 192 tokens. The honest conclusion is that the truncation
theory was wrong: the 12% gap is the model getting the task wrong, not running
out of room.

### 09 — a wider LoRA bought fidelity and paid for it in memorisation

Rank 8 → 16, alpha moved with it so the scaling factor is unchanged, 800-step
budget untouched. This isolates capacity from schedule.

| variant | FID ↓ | KID×1000 ↓ | CLIP ↑ | top-5 | mem_frac_ge_095 |
|---|---|---|---|---|---|
| base SD 1.5 | 103.7 ± 2.7 | 48.5 ± 2.7 | 31.96 ± 0.18 | 0.140 ± 0.020 | 0.015 ± 0.009 |
| r8 @ 800 (committed) | 57.8 ± 4.0 | 19.9 ± 3.2 | **33.29 ± 0.17** | **0.110 ± 0.005** | **0.432 ± 0.029** |
| r16 @ 800 | **55.0 ± 0.2** | **18.1 ± 1.3** | 33.03 ± 0.12 | 0.092 ± 0.008 | 0.542 ± 0.023 |
| *real vs real (floor)* | *25.7* | *−0.08* | *31.85* | *0.100* | *0.955* |

Fidelity improved and the seed spread collapsed (FID ±4.0 → ±0.2, KID ±3.2 →
±1.3), which is the signature of a genuinely better-fit adapter rather than a
lucky seed. But two costs came with it, both with bootstrap CIs that exclude 0:

- **memorisation rose**, `mem_frac_ge_095` 0.432 → 0.542 and `mem_sim` +0.044
  [+0.040, +0.049]. The README already documents that this threshold cannot
  distinguish "learned the domain" from "copying" in a corpus of background-free
  specimen photos — real held-out images of *other* species score 0.955 — so
  this is a warning, not a verdict, but it moved in the wrong direction by more
  than the FID gain is worth pretending about.
- **CLIP score fell** slightly, 33.29 → 33.03, and the paired 800-vs-400
  comparison within this run is −0.246 [−0.371, −0.118]. Top-5 species retrieval
  fell by 0.048 with a CI that now excludes 0, where it previously straddled it.
  Text alignment is slightly worse at rank 16.

Adopted on the primary metric (KID/FID), with the memorisation caveat written
into the README rather than buried. `configs/main.yaml` keeps `rank: 16` and
`reports/kaggle_t4/main/` has been replaced with this run.

#### A second lever on 09: twice the budget (reverted)

The committed run ended while FID was still falling (62.7 @400 → 55.0 @800), so
the next lever was more steps: `steps: 800 → 1600`, checkpoints
`[400, 800, 1600]`, everything else fixed (rank 16, alpha 16, lr 1e-4, warmup
50, batch 4, seeds 0–2). One thing the config does not make obvious: `lr_at()`
runs its cosine over `tc.steps`, so doubling the budget also **stretches the
schedule**. The 400 and 800 points in this run are therefore not a reproduction
of the committed rows — they are the same step counts on a slower decay.

| variant | FID ↓ | KID×1000 ↓ | CLIP ↑ | top-5 | mem_frac_ge_095 |
|---|---|---|---|---|---|
| base SD 1.5 | 103.663 ± 2.738 | 48.508 ± 2.670 | 31.961 ± 0.175 | 0.140 ± 0.020 | 0.015 ± 0.009 |
| r16 @ 400, 1600-step schedule | 64.091 ± 3.026 | 27.071 ± 3.455 | 33.205 ± 0.172 | 0.093 ± 0.008 | 0.445 ± 0.107 |
| r16 @ 800, published (800-step schedule) | **54.956 ± 0.212** | **18.100 ± 1.313** | 33.027 ± 0.115 | 0.092 ± 0.008 | 0.542 ± 0.023 |
| r16 @ 800, 1600-step schedule | 57.888 ± 1.705 | 23.138 ± 3.229 | 33.064 ± 0.179 | 0.073 ± 0.025 | 0.500 ± 0.031 |
| r16 @ 1600 | 54.596 ± 3.213 | 22.374 ± 3.982 | 32.811 ± 0.228 | 0.083 ± 0.025 | 0.638 ± 0.063 |

Reverted, on both halves of the pre-registered rule. FID fell by 0.36
(54.596 against 54.956), which is inside the 95% interval of the published mean
(±0.53 over three seeds) and a fifth of the new run's own seed spread; KID — the
metric this project treats as primary, because it is unbiased at *n* = 200 — rose
from 18.100 to 22.374. It does beat its own schedule's 800-step point (22.374
against 23.138), so fidelity is still improving with steps; it simply never gets
back to the published level on this curve. Memorisation rose again,
0.542 → 0.638.

Two things this run does establish:

- **The published 800-step number depends on the schedule annealing to zero
  inside the budget.** At 800 steps on the stretched schedule the model is worse
  than the published 800-step model on all three seeds (57.888 against 54.956;
  +1.97, +4.81, +2.02). "More steps" and "same learning-rate trajectory" are not
  separable in this design, so the honest next lever would be a fixed schedule
  with a longer tail — annealing the same curve — rather than a longer budget
  that redefines it.
- **Generation is deterministic; training is what moved.** The base row
  reproduced bit-for-bit per seed (FID 101.581 / 102.645 / 106.765 and KID
  45.427 / 50.138 / 49.961 identical to the committed run, across a changed
  dependency stack), while every LoRA row differs — and the training log says
  why: at step 100 the learning rate is 9.8907e-5 in the published run and
  9.9743e-5 here, at step 150 it is 9.5677e-5 against 9.8976e-5. The adapters
  were trained on a different curve by construction, so no row from this run is
  comparable with a committed row and none were merged into
  `reports/kaggle_t4/main/`.

The attempt is archived with its own provenance in
`reports/kaggle_t4/attempt_lora1600/` (`env.txt` and `versions.txt` show
transformers 5.20.2 → 5.24.0 and diffusers 0.42.0 → 0.43.0 among others).
`configs/main.yaml` is back to `steps: 800`, `checkpoints: [400, 800]`, so the
config again matches the published table.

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
