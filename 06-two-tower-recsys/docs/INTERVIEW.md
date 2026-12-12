# P6 interview questions

**1. Your first two-tower lost to BPR-MF. What did you change, and how do you know it is not overfitting?**

The loss was diagnosed, not tuned away with a bigger model. The no-logQ ablation showed the network's remaining error was a popularity bias: it was pushing down the items that dominate the test period. So I added exactly one scalar at inference, `score + α · log1p(item count)`, with α chosen per seed on the **validation** period out of a 9-point grid and then frozen. With α = 0.1, 0.05, 0.1 the model goes from 0.090 to **0.105 recall@20**, against 0.097 for BPR-MF and 0.092 for popularity. The paired bootstrap over 1,188 test users gives +0.0081 over BPR-MF, 95% CI [+0.0034, +0.0129], and +0.0157 over the identical network with α = 0 — both exclude zero. The test period is untouched by the selection, α = 0 reproduces the plain model exactly, and the validation curve rises and then falls, so the pick is not a grid edge. What it costs is stated in the README: coverage@20 drops from 0.36 to 0.13.

**2. Why a global time split instead of leave-one-out?**

With leave-one-out or a random split, a model can train on ratings made after the test ratings. That leaks future popularity and inflates the scores. A global cutoff means every model sees only the past. The price is a small, hard test set: 1,188 users, 195 of them with no train ratings, and 50 positives on movies that did not exist in train.

**3. What does logQ correction do, and how do you know it matters?**

With in-batch negatives, an item is sampled as a negative roughly in proportion to its popularity, so the softmax learns to push popular items down. Subtracting log q(item) from each logit undoes that sampling bias. The ablation without it drops recall@20 from 0.090 to 0.044, a gap of +0.046 with CI [+0.041, +0.052], and moves 72% of its recommendations into the tail. So logQ is effectively a popularity dial, and the prior in question 1 is the same dial applied at the other end. Having both ends measured is what made the fix obvious.

**4. The winning row has worse coverage than the model it replaces. Which number is right?**

Both are measurements; which one matters is a product decision. The test period rewards popularity: 47% of liked test pairs are on the top-10% items. The plain two-tower covers 36% of the catalogue at k=20 and hits 1.4% of tail pairs, against 0.5% for BPR-MF; the prior model covers 13% and hits none. Its head-item hit rate is 0.172, higher than the popularity list's 0.161, which is exactly why recall@20 rises. Offline recall is biased toward what users were already shown, so I report the prior model as "best recall@20 on this split", not "best recommender", and the validation curve makes α an explicit lever for a product team that values discovery.

**5. Why HNSW if the catalogue has only 3,883 items?**

At this size I would not need it: flat search is exact and takes 0.07 ms. I benchmarked HNSW to show the trade-off: ef=32 gives 0.9906 recall vs exact at 0.030 ms p50, about half the flat latency, and ef=128 gives 0.9999. At 10⁶ items flat search grows linearly while HNSW stays roughly logarithmic, and that is where the ef setting becomes a real recall/latency knob. The prior is a rerank over a wider candidate pool, so serving it costs one extra vector read per candidate, not a second index.

**6. You also tried replacing the history ID embedding with the item tower's own encoder. Did it work?**

No, and it stays in the table as a negative: 0.088 vs 0.090 for the plain tower, bootstrap −0.0019, CI [−0.0055, +0.0015]. Sharing the encoder sounds like a free parameter saving and a way to score unseen movies from a user's history, but on this dataset the separate 30-slot history embedding was already learning that, and the shared version only added optimisation noise. Reporting it costs nothing and stops me from claiming the architecture is better than it is.
