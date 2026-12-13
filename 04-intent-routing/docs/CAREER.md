# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/04-intent-routing` (monorepo). Standalone name if split out: `intent-routing`

**Resume bullet**
- Built a 77-class banking intent classifier. A tuned TF-IDF + logistic regression baseline reached 0.913 test macro-F1 at 2.3 ms per message on CPU. A fine-tuned DistilBERT reached 0.921 ± 0.006, but a paired bootstrap showed that gap was within noise; re-weighting the loss by inverse class frequency — on a rule fixed before the run — moved it to 0.926 ± 0.002, and a pre-registered 50/50 probability blend with the TF-IDF baseline took it to **0.934 ± 0.002** (+0.021 over the baseline, bootstrap CI excludes zero). The blend costs calibration (ECE 0.057 against 0.021) and runs both models, so the weighted DistilBERT stays the choice when the confidence score drives the human hand-off. The project also ships a model card, error analysis by class and by message length, and CI-tested code.

**LinkedIn post (draft)**
> Is a transformer worth it for intent classification? I compared a tuned TF-IDF + logistic regression baseline with a fine-tuned DistilBERT on Banking77 (77 intents, CC BY 4.0).
>
> - The baseline already reaches 0.913 macro-F1 and answers in about 2 ms on a CPU.
> - Plain DistilBERT: 0.921 ± 0.006 — the 95% CI for its gain over the baseline included zero, so I could not claim a win.
> - The fix that worked was not more epochs (that attempt moved nothing). Inverse-frequency class weights for the rare intents, chosen by a rule fixed before the run: 0.926 ± 0.002 macro-F1, +0.013 over the baseline with a CI that excludes zero, and ECE 0.021 against 0.063.
> - The two families turned out to be wrong on different messages, so a 0.5/0.5 probability blend — weight fixed in advance, nothing retrained — reached **0.934 ± 0.002**: +0.0086 over the weighted model, positive on all three seeds, bootstrap CI [+0.002, +0.012].
> - Cost: calibration. The blend's ECE is 0.057, because averaging a calibrated model with an over-confident one gives over-confident probabilities. Accuracy first → blend; trustworthy confidence → the weighted model alone.
> - Honest caveats: most of the weighting's own +0.004 came from the seed where it was worst (the spread narrowed ±0.006 → ±0.002), and a second training draw has since come back at +0.0000 for the weighting while the blend replicated (+0.0125) — so the weighting looks like a no-op and the blend is the real lever. Choosing the blend weight on validation instead of fixing it at 0.5 costs about 0.006, which is the optimism in the hand-picked number. Both runs share Banking77's single test set.
> - Most remaining errors are between near-duplicate intents (`top_up_failed` vs `top_up_reverted`, `verify_my_identity` vs `why_verify_identity`).
>
> Code, tests and the model card: [repo link]
