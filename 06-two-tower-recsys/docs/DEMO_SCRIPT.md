# P6 60-second demo script

1. **(0-10 s)** "This recommends movies from MovieLens-1M. Every model is trained on the past and tested on the future, so nothing leaks."
2. **(10-27 s)** Show the results table. "BPR matrix factorisation gets 0.097 recall@20 and popularity 0.092. My two-tower gets 0.090, so it loses. Then I add one scalar — the popularity prior, weight chosen on the validation period — and the same network reaches **0.105**. The bootstrap says that +0.008 over BPR is real: its 95% interval starts at +0.003."
3. **(27-42 s)** Show the ablation rows and the head/tail table. "Removing logQ correction halves recall, to 0.044. Side features add 0.013. And here is the honest cost: the prior takes catalogue coverage from 0.36 down to 0.13 and gives up all the tail hits. It wins this metric partly by behaving more like a popularity ranker — so I report it as best-on-recall, not best recommender."
4. **(42-55 s)** Start `uvicorn movierec.service:app`. Call `/recommend/1?k=5`, then POST `/recommend/cold` with three liked Disney films. "Brand-new users get personalised results from three movies and demographics, with no retraining. The service loads the exported prior, so what you see is the ranking that was scored."
5. **(55-60 s)** "Next experiment: a diversity-aware objective, or an online test. Offline recall alone would keep pushing me toward the popularity list."
