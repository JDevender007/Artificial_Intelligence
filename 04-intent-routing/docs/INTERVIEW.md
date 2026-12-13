# P4 interview questions

**1. Why macro-F1 and not accuracy?**
Every intent counts equally in macro-F1. The test set is balanced (40 per intent), so the two numbers come out close here. On real traffic, though, rare intents such as `compromised_card` matter more than their frequency, and macro-F1 stops a weak rare class from hiding behind easy frequent ones.

**2. How did you make sure the TF-IDF baseline was not a straw man?**
I used word 1-2-grams plus char 2-5-grams, sublinear TF and a C grid chosen on val. When the first grid picked its top value (C=20), I widened the grid and reran it, so the selected C is an interior optimum. I counted the spelling variants in the data ("top up" / "top-up" / "topup") to justify the char n-grams.

**3. Your TF-IDF std is 0.000 over 3 seeds. Is that a bug?**
No. Logistic regression with lbfgs is a convex problem with a deterministic solver, and the split is fixed, so the seed changes nothing. The seeds matter for DistilBERT (initialisation of the classifier head, data order, dropout). For the TF-IDF vs DistilBERT question I use a paired bootstrap over test examples, which measures the uncertainty that comes from the test sample.

**4. How do you know the DistilBERT gain is real?**
There are three comparisons, and I answer them separately. Against TF-IDF, the weighted model's gap is +0.013 macro-F1, positive on all three seeds, with a seed-0 paired-bootstrap 95% CI of [+0.0040, +0.0221] — outside the test-sample noise. The unweighted model's +0.0019 was not (CI [-0.0078, +0.0115]). Against the unweighted model, the mean gain is +0.0042 but the paired differences are +0.0111 / +0.0009 / +0.0007, so a 3-seed t-test is about 1.2: I read that as "the weighting removed the bad seed and halved the spread", not as a uniform lift. Against both, the 50/50 blend is +0.0086 over the weighted model and positive on every seed (+0.0066 / +0.0080 / +0.0111, bootstrap CI [+0.0020, +0.0119]) — that one is not carried by a single seed. Every rule was written down before the numbers it judges, and the README shows the seed table next to the CIs rather than only the summary.

**5. Why does the blend not become the recommended model everywhere?**
Because it wins on accuracy and loses on calibration: ECE 0.057 against 0.021 for the weighted model alone, since averaging a calibrated model with an over-confident one (TF-IDF, ECE 0.063) produces over-confident probabilities. Anywhere the confidence score is the interface — the threshold that hands a message to a human — that is the wrong trade. It also runs both models, so it costs about 40 ms per CPU request instead of 30. So the honest answer is two rows rather than one headline: accuracy first → blend, calibrated confidence → weighted DistilBERT. If I needed both, the next step is temperature scaling on the blend, checked with ECE, which I have not tested.

**6. What would you change before putting this in production?**
I would add an out-of-scope class trained with real "none of these" messages instead of only a confidence threshold. I would also calibrate the model (temperature scaling, checked with ECE), mask PII before logging, and monitor the predicted-intent distribution for drift. On latency: on a 4-core CPU, the weighted model is 30 ms per request vs 9.4 ms for TF-IDF, and 30× slower in batches; on a T4 it takes 5.8 ms. For one-at-a-time routing on CPU I would still ship it, because 30 ms is below human typing time and the throughput limit only bites in batch.

**7. Why class weights rather than oversampling the rare intents?**
Because the objective and the metric disagreed. The test set is balanced and scored by macro-F1, while training has 35-187 rows per intent; inverse-frequency weights put that correction inside the loss. Oversampling changes the epoch length and the schedule (so the tuned lr and step count stop transferring) and duplicates exact sentences, which invites memorisation. Normalising the weights to mean 1 keeps the gradient scale. Inference is unchanged, because the weights only touch training. The per-intent table is the check: the mean gain is largest in the rarest quartile of training counts, +0.009 against +0.002 to +0.004 elsewhere — real, but weaker than the mechanism alone would predict.
