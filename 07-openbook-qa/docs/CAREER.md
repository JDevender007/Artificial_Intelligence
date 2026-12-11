# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/07-openbook-qa` (monorepo). Standalone name if split out: `openbook-qa`

**Resume bullet** (numbers from `reports/kaggle_t4/squad/results.md` and `bootstrap.md`)
- Built an open-book QA system on SQuAD 2.0 (CC BY-SA 4.0) with an article-level split that rules out leakage, a 2×4 retrieval ablation chosen on validation only, and six generation arms on 1,000 held-out questions. A QLoRA fine-tune of Qwen2.5-1.5B trained to answer from retrieved passages raised F1 from 0.257 (plain RAG) to 0.735 ± 0.008 over 3 seeds (paired 95% CI of the gain [+0.45, +0.51]). It also cut hallucinated answers to unanswerable questions from 47% to 5.4% and raised citations that contain the answer from 38% to 95%, for about 93 min of training per seed on a free T4. The write-up reports the costs as well: a 39% false-abstain rate on answerable questions, and plain RAG scoring below no-retrieval prompting.

**LinkedIn post (draft)**
> Most RAG demos show one answer and stop. The interesting question is which half is broken — the retriever or the reader.
>
> I built the boring version: SQuAD 2.0, an article-level split, a retrieval ablation picked on validation only, and six arms scored on the same 1,000 questions (half of them unanswerable).
>
> What the numbers said:
> - The retriever was fine: the right passage was in the top 5 for 95.5% of questions.
> - Plain RAG with a 1.5B model still scored *below* prompting without retrieval (F1 0.257 vs 0.302), because it answered 47% of the unanswerable questions anyway.
> - A 4-bit QLoRA fine-tune trained on retrieved passages, with 20% of gold passages dropped, reached F1 0.735. It cut hallucinated answers to 5.4% and made 96% of citations contain the answer.
> - The cost: it now refuses 39% of the answerable questions. That number is in the table, not hidden behind the headline.
> - The reranker made retrieval *worse* on 100-word windows. 4-bit inference was both less accurate and slower than fp16 on a T4.
>
> Tables, raw predictions and seeds are in the repo — [repo link]
