# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/06-two-tower-recsys` (monorepo). Standalone name if split out: `two-tower-recsys`

**Resume bullet**
- Built a MovieLens-1M recommender on a leak-free temporal split: popularity, BPR-MF and a feature two-tower model with logQ-corrected sampled softmax, served through a FAISS HNSW index (0.991 recall vs exact) and a FastAPI cold-start endpoint. Diagnosed the tower's popularity bias with ablations, then fixed it with a validation-selected popularity prior: 0.090 → 0.105 recall@20, beating BPR-MF's 0.097 (paired bootstrap +0.008, 95% CI [+0.003, +0.013]) at the cost of catalogue coverage (0.36 → 0.13), which is reported rather than hidden.

**LinkedIn post (draft)**
> My first two-tower recommender lost to matrix factorisation. The useful part was finding out why.
>
> On MovieLens-1M with a strict time split (train on the past, test on the future), recall@20:
> - BPR-MF: 0.097. Popularity: 0.092. My two-tower with side features: 0.090.
> - The ablation with logQ correction removed scored 0.044 and put 72% of its recommendations in the long tail. That told me the model's remaining error was popularity bias, not capacity.
>
> So I added one inference scalar — score + α·log1p(item count) — with α chosen on the validation period and frozen before the test period was scored. Same network, one number, 0.105 recall@20: +0.008 over BPR-MF with a bootstrap interval that excludes zero.
>
> The cost is in the same README: catalogue coverage at k=20 falls from 0.36 to 0.13 and the tail hits go to zero. It wins this metric partly by behaving more like a popularity ranker, so I call it "best on recall@20", not "best recommender".
>
> I also tried sharing the item encoder for the history. It lost by 0.002 inside the noise, so it is in the table as a negative.
>
> Code, ablations, FAISS/FastAPI serving: [repo link]
