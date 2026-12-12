# Reverted attempt — 1600 LoRA steps (not the published report)

This directory is the output of one Kaggle T4 run that changed a single setting:
`train.steps 800 → 1600`, `checkpoints [400, 800, 1600]`. Rank 16, alpha 16,
lr 1e-4, warmup 50, batch 4 and seeds 0–2 are unchanged. The files here were
produced by the same code as [`../main/`](../main/), and are archived rather than
merged so that no table mixes two runs.

**It was not adopted.** FID 54.596 ± 3.213 against the published
54.956 ± 0.212 — inside the published seed interval — while KID×1000 rose
18.100 → 22.374 and `mem_frac_ge_095` 0.542 → 0.638.

**The 400 and 800 rows here are not a reproduction of `../main/`.** `lr_at()` in
`src/sdlora/gpu.py` runs its cosine over `steps`, so a longer budget stretches
the learning-rate schedule; the same step count is a different point on a
different curve. At 800 steps on the stretched schedule the model is worse than
the published one on all three seeds (57.888 vs 54.956). The base row, which
involves no training, reproduced bit-for-bit, which is what shows the difference
is the schedule rather than the dependency stack (see `env.txt`/`versions.txt`
for the stack that produced this run).

Discussion: `docs/ACCURACY_SWEEP.md` §09. Published numbers: [`../main/results.md`](../main/results.md).
