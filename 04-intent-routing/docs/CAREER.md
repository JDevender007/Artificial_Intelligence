# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/04-intent-routing` (monorepo). Standalone name if split out: `intent-routing`

**Resume bullet**
- Built a 77-class banking intent classifier. A tuned TF-IDF + logistic regression baseline reached 0.913 test macro-F1 at 2.3 ms per message on CPU. A fine-tuned DistilBERT reached 0.921 ± 0.006, but a paired bootstrap showed that gap was within noise; re-weighting the loss by inverse class frequency — on a rule fixed before the run — moved it to **0.926 ± 0.002**, a +0.013 gap over the baseline whose 95% CI excludes zero, and cut calibration error from 0.063 to 0.021 ECE. On the same 4-core CPU it costs 30 ms per request (3.2× TF-IDF) and 5.8 ms on a T4. The project also ships a model card, error analysis by class and by message length, and CI-tested code.

**LinkedIn post (draft)**
> Is a transformer worth it for intent classification? I compared a tuned TF-IDF + logistic regression baseline with a fine-tuned DistilBERT on Banking77 (77 intents, CC BY 4.0).
>
> - The baseline already reaches 0.913 macro-F1 and answers in about 2 ms on a CPU.
> - Plain DistilBERT: 0.921 ± 0.006 — the 95% CI for its gain over the baseline included zero, so I could not claim a win.
> - The fix that worked was not more epochs (that attempt moved nothing). Inverse-frequency class weights for the rare intents, chosen by a rule fixed before the run: 0.926 ± 0.002 macro-F1, +0.013 over the baseline with a CI that excludes zero, and ECE 0.021 against 0.063.
> - Cost: 30 ms per request on a 4-core CPU (3.2× TF-IDF), 5.8 ms on a T4. The weights are free at inference.
> - Honest caveat: most of the +0.004 over the unweighted model came from the seed where it was worst; the spread tightened from ±0.006 to ±0.002, so part of the gain is stability.
> - Most remaining errors are between near-duplicate intents (`top_up_failed` vs `top_up_reverted`, `verify_my_identity` vs `why_verify_identity`).
>
> Code, tests and the model card: [repo link]
