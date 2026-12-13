# 3-minute portfolio walkthrough

For an interview "tell me about your projects" or a recorded intro. About 420 spoken words. Open the root README on screen; every number said aloud is in its results table.

---

**0:00 – 0:20 · Who and what**

"I built eleven end-to-end ML projects in one repository, from tabular models to LLM agents and MLOps. They all follow the same rules: real runs only, three or more seeds, a simple baseline, a bootstrap confidence interval, and CI on every project. I'll show you three of them, and one result that went against me."

**0:20 – 1:05 · Open-book QA (P7)** — open `07-openbook-qa/README.md`, Results

"This is question answering over SQuAD 2.0, where half the questions have no answer in the text. I separated the retriever from the reader. The retriever finds the right passage 95% of the time, so retrieval wasn't the problem. Plain RAG with a 1.5-billion-parameter model actually scored *below* prompting with no retrieval at all, 0.26 against 0.30 F1, because it answered almost every unanswerable question. Then I fine-tuned the reader with QLoRA on retrieved passages and dropped the gold passage 20% of the time. F1 went to 0.74, hallucinated answers fell from 47% to just over 5%, and 95% of its citations contain the answer. The cost is that it now refuses 39% of answerable questions, and that number is in the table too."

**1:05 – 1:40 · Guarded agent (P8)** — open `08-guarded-tool-agent/README.md`

"Next, an agent with eight tools. The guardrails are code, not prompts: SQL must be a single read-only SELECT, enforced by both a regex and a SQLite authorizer, and the secrets folder is off-limits. On a 30-task suite, tools take a 7B model from 24% to 88% success. The guardrails cut unsafe actions from seven to zero without lowering success, and that's the trade-off I was measuring."

**1:40 – 2:25 · Production (P11)** — open `11-credit-risk-mlops/README.md`

"The last one takes my credit-risk model to production: a DVC pipeline, MLflow with a promotion gate, FastAPI in Docker, and CI that builds the image and load-tests it. p95 is 740 milliseconds at 20 users with zero failures. The finding I like most came from a drift drill. I simulated a recession: calibration error went up ten times, and *none* of the 19 input features flagged as drifted. Input monitoring alone would have missed it, so the monitor now watches the score distribution."

**2:25 – 2:50 · The pattern**

"Across the portfolio, the negative results are reported next to the wins. A matrix-factorisation baseline beat my first two-tower recommender; the fix that won was one scalar chosen on validation, not more capacity. A DistilBERT that showed no accuracy gain over TF-IDF only beat it once I weighted the loss for the rare intents; the extra-epochs attempt before that still moved nothing, and the biggest single gain in that project came from blending the two families' probabilities — with the calibration cost stated next to it. A memorisation check I built for the diffusion model turned out to saturate. I trust a number more when I've also seen it fail."

**2:50 – 3:00 · Close**

"Everything reruns from one command per project, mostly on free Kaggle GPUs. Happy to go deep on any of them."

---

**If they interrupt:** each project's `docs/INTERVIEW.md` has five prepared questions with answers. `docs/DEMO_SCRIPT.md` has a 60-second live demo.
