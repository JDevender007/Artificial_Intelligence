# P4 60-second demo script

1. **(0-10 s)** "A bank gets thousands of messages a day. This routes each one to one of 77 intents, so it reaches the right team."
2. **(10-25 s)** Show the results table: majority, TF-IDF + LR, and DistilBERT with and without class weights, with macro-F1, accuracy and ECE as mean ± std over 3 seeds. Plain DistilBERT 0.921 vs TF-IDF 0.913, and the paired-bootstrap CI for that gap includes zero. Re-weighting the loss for the rare intents took it to 0.926 ± 0.002: +0.013 over the baseline with a CI of [+0.004, +0.022], and ECE 0.021 against 0.063.
3. **(25-40 s)** Show the latency table: on the same 4-core Kaggle CPU, TF-IDF takes 9.4 ms per request and the weighted DistilBERT 30 ms; on a T4 it takes 5.8 ms. Then the question: is 1.3 accuracy points and 3× better calibration worth 3× the CPU time? One message at a time, yes; thousands per second per core, no.
4. **(40-55 s)** Run `python scripts/predict.py --run outputs/banking77 --model tfidf_lr --threshold 0.5 "I'm starting to think my card is lost because it still hasn't arrived"`. It shows a low-confidence `card_arrival` / `lost_or_stolen_card` split, and the message is handed to a human.
5. **(55-60 s)** "The model card lists the weakest intents and the limits: a closed set, one domain, and PII handling."
