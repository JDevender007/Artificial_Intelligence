# Open-book QA on SQuAD 2.0: retrieval ablation + QLoRA reader

![CI](https://github.com/JDevender007/Artificial_Intelligence/actions/workflows/p7-ci.yml/badge.svg)

Open-book question answering that answers only from retrieved passages, cites the passage it used, and abstains when the corpus does not contain the answer. The point is not "a RAG demo": it is a **controlled four-way comparison** — base model, prompt-only, RAG, and a QLoRA fine-tune — on the same held-out questions, scored with the same metrics.

> **Status:** complete. The full run (`configs/squad.yaml`) finished on a Kaggle T4 and its outputs are committed under [`reports/kaggle_t4/`](reports/kaggle_t4/). Every number below is copied from those files.

**Headline:** on 1,000 held-out SQuAD 2.0 questions (53% unanswerable), the RAG-trained QLoRA reader (`rag_ft`) reaches **F1 0.735 ± 0.008** (3 seeds). Plain RAG with the same 1.5B model gets 0.257, and closed-book prompting gets 0.302. Paired bootstrap vs `rag`: +0.478, CI [+0.445, +0.512]. Citations name a passage that contains the answer 96% of the time, against 38% for plain RAG. The honest negative: **plain RAG scored lower than prompting with no retrieval**. Retrieval found the right passage 95.5% of the time, but the untuned reader answered nearly every unanswerable question.

## Problem and success criteria

| | |
|---|---|
| Task | Extractive QA over a passage set, plus abstention on unanswerable questions (SQuAD 2.0 format) |
| Primary metric | **F1** on the full test set (answerable + unanswerable), and **EM** |
| Secondary | answerable-only F1, no-answer accuracy, false-abstain rate, citation rate, context recall, faithfulness, ms/question |
| Baseline to beat | the same model **without** retrieval (`base`), and prompt-only (`prompted`) |
| Comparison of interest | RAG vs QLoRA fine-tune (`ft_closed` = closed-book fine-tune, `rag_ft` = fine-tune trained to answer from retrieved passages) |
| Done when | 3 seeds per trained variant, bootstrap CI on the F1 difference vs `rag`, a retrieval ablation (2 chunkers × 4 methods × k ∈ {1,5,20}), and an error analysis by outcome bucket |

Why F1 on the *whole* test set: SQuAD 2.0 mixes answerable and unanswerable questions, so a model that always answers looks fine on F1 alone and a model that always abstains looks fine on no-answer accuracy. Reporting both, plus the false-abstain rate, makes the trade-off visible.

## Data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar, Jia & Liang, 2018). **License: CC BY-SA 4.0.** 150k questions, 50k of them unanswerable, written against ~500 Wikipedia articles.

Downloaded by `src/ragqa/data.py` straight from `rajpurkar.github.io` into `data/raw/` (with retries and a resume-safe temp file). No `datasets` dependency.

**Split — no leakage by construction:**

1. SQuAD's own **train** and **dev** article sets are disjoint, so fine-tuning data never shares an article with the evaluation questions.
2. The dev articles are split again, by article, into a **validation** set (used only to choose the chunker/method/k) and the **test** set.
3. `n_train_examples=6000` are sampled from SQuAD train only.
4. The retrieval setup is chosen on validation recall@k, never on test scores.

## Approach

```mermaid
flowchart LR
    A[SQuAD 2.0<br/>train + dev] --> B[split by article]
    B --> V[val articles<br/>choose retrieval setup]
    B --> T[test articles<br/>scored once]
    B --> F[train articles<br/>6000 SFT examples]
    T --> C{chunking<br/>paragraph | window 100/25}
    C --> R1[BM25]
    C --> R2[dense BGE-small]
    R1 --> H[hybrid RRF k=60]
    R2 --> H
    H --> RR[rerank BGE-reranker<br/>top-20 -> top-5]
    RR --> G{generator: Qwen2.5-1.5B-Instruct}
    G --> P1[base]
    G --> P2[prompted]
    G --> P3[rag / rag_nf4]
    F --> L[QLoRA r=16 alpha=32<br/>2 modes x 3 seeds]
    L --> P4[ft_closed / rag_ft]
    P1 --> M[EM, F1, no-ans acc,<br/>context recall, faithfulness,<br/>citation checks, ms/q]
    P2 --> M
    P3 --> M
    P4 --> M
```

Design choices, one recommendation each:

- **Retrieve 5 passages, not 20.** A 1.5B reader is assumed to degrade with more distractors. k_context was fixed in advance, not ablated; only recall@k was measured.
- **The retrieval setup is chosen by the pipeline, not by hand.** All 8 chunker × method combinations run on validation, and the best recall@5 wins. This run chose **window + hybrid** (val recall@5 0.940, MRR@10 0.816). The reranker was a candidate, not a default, and it lost.
- **Abstain by prompt + a fixed rule, not by a trained classifier** — one fewer model to fail silently, and the false-abstain rate makes the cost visible.
- **QLoRA r=16 on all projections.** It trains 18.5M of 907M parameters (2%) in 4-bit on a T4. Other ranks were not tried.
- **`p_drop_gold=0.2` in the RAG fine-tune** — 20% of answerable training examples are given without their gold passage, so the model learns to abstain instead of hallucinating when retrieval misses.

## Repository layout

```
07-openbook-qa/
├── configs/            squad.yaml (full), smoke.yaml (GPU, minutes), test.yaml (synthetic, no torch), serve.yaml
├── src/ragqa/          bm25 chunking config data retrieve generate hf metrics prompts experiment explain utils
│                       api serving (HTTP layer + retrieval/gate/reader; no torch)
├── scripts/            run_experiment.py  ask.py  make_notebook.py  export_model.py
├── tests/              test_retrieval, test_text_metrics, test_pipeline (fakes), test_serving_api (synthetic corpus)
├── notebooks/          kaggle_run.ipynb  (thin wrapper: clone -> install -> smoke -> full)
├── reports/kaggle_t4/  committed run: squad/ (full) and smoke/, env.txt, versions.txt
├── docs/               CAREER.md  DEMO_SCRIPT.md  INTERVIEW.md  RUNBOOK.md
├── Dockerfile  docker-compose.yml  requirements-serve.txt  MODEL_CARD.md
├── pyproject.toml  requirements.txt  requirements-gpu.txt  requirements-dev.txt  requirements-ci.txt
└── README.md
```

`src/ragqa/hf.py` is the **only** module that imports torch/transformers/peft/bitsandbytes, and it imports them lazily — which is why all 44 tests run in CI with no GPU stack installed.

## Setup and run

```powershell
cd "D:\Projects\Artificial Intelligence\07-openbook-qa"
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -r requirements.txt
pip install -e . --no-deps

pytest -q                      # 44 tests, fake backends, synthetic corpus, no download
ruff check .

# Ask a single question from the CLI (needs the GPU extras)
pip install -r requirements-gpu.txt
python scripts\ask.py "Who wrote the novel Dune?" --config configs\squad.yaml
```

Full experiment (Kaggle T4 or Colab; ~GPU hours, resumable — finished stages are skipped on re-run):

```powershell
python scripts\run_experiment.py --config configs\squad.yaml
```

Fast plumbing check on a GPU (0.5B model, 40 val questions, 4 QLoRA steps):

```powershell
python scripts\run_experiment.py --config configs\smoke.yaml
```

Paper-mill sanity check with no downloads at all (synthetic SQuAD-format files, fake backends):

```powershell
python scripts\run_experiment.py --config configs\test.yaml
```

Serve the retrieval half — no GPU, no checkpoint, no dataset at request time:

```powershell
python scripts\export_model.py --config configs\serve.yaml   # downloads SQuAD once, writes artifacts/ (~1.5 MB)
uvicorn ragqa.api:app                                        # reads RAGQA_ARTIFACT (default artifacts/)
```

```bash
curl localhost:8000/health
curl localhost:8000/ready
curl -X POST localhost:8000/predict -H "content-type: application/json" \
     -d '{"questions": ["Who wrote the novel Dune?"], "k": 5}'
```

## Serving (retrieval + abstention)

The API is in `ragqa.api`, the ranking and the quote in `ragqa.serving` (so the mechanics are tested
without HTTP). What ships is the half of this project a clean checkout can rebuild: **BM25 over the
2,038 `window` chunks of the SQuAD dev corpus**, plus a calibrated abstention gate. The fine-tuned
Qwen2.5-1.5B reader is not served — its weights and adapter are not in git and a CPU image cannot run
them.

| endpoint | answers |
|---|---|
| `GET /health` | liveness only; never touches the artifact |
| `GET /ready` | 503 with the reason until the artifact loads |
| `GET /model` | chunker, threshold, artifact SHA-256, the measured metrics, versions |
| `POST /predict` | `{questions: [...], k: 5}` → a quoted sentence with a citation, or an explained abstention |

Three things worth knowing:

- **The served retriever reproduces the committed row exactly.** Recall@1/5/20 and MRR@10 on test are
  0.751 / 0.923 / 0.972 / 0.822 — the same digits as `retrieval.md` for `window + bm25`, because it is
  the same corpus, chunker and scorer. Only the latency differs (1.5 ms here vs 0.2 ms on a T4, timed
  through the service class).
- **The abstention gate is a measured negative, not a win.** It is the `standout` statistic: how far
  the best passage sits above the rest of its pool, in sigmas. Chosen on validation, it refuses 37% of
  questions whose answers are genuinely outside the corpus, at the cost of 18% of answerable ones —
  balanced accuracy 0.59. And on SQuAD 2.0's own unanswerable questions it is at chance (0.505),
  which is the report's whole finding: telling "not answerable" from "answerable" in the same paragraph
  needs a trained reader, not a retrieval score. Both numbers are in `MODEL_CARD.md`.
- **Answers are quotes, not extractions.** The served reader is a deterministic sentence-level
  baseline: F1 0.197 and EM 0.000 (a sentence never equals a 3–4 word span), with a gold answer inside
  the quote 63.6% of the time. That is far below `rag_ft`'s 0.735 F1 and the API says so in its
  `reader` field. The citation and the abstention are the deliverable; the sentence is a pointer.

Operating notes: [`docs/RUNBOOK.md`](docs/RUNBOOK.md). Served-vs-committed tables, the gate's
negative result, licensing and logging privacy: [`MODEL_CARD.md`](MODEL_CARD.md).


`torch` is **not** pinned: the CUDA build comes from the Kaggle/Colab image. The versions the committed run actually used are recorded in [`reports/kaggle_t4/env.txt`](reports/kaggle_t4/env.txt): torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, bitsandbytes 0.50.2, accelerate 1.15.0, Tesla T4. The full pip list is in `versions.txt`.

## Results

Kaggle T4, `configs/squad.yaml`. **Test set:** 1,000 questions from 27 dev articles, 53% unanswerable. **Validation:** 300 questions from 8 other dev articles. **Training sample:** 6,000 questions from SQuAD train. Trained variants report mean ± std over seeds 0, 1 and 2; the rest are single deterministic runs (greedy decoding).

### Generation arms — from [`reports/kaggle_t4/squad/results.md`](reports/kaggle_t4/squad/results.md)

| variant | em | f1 | has_ans_f1 | no_ans_acc | false_abstain | context_recall | faithfulness | cite_rate | cite_supports_answer | cite_gold | ms_per_q | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.001 | 0.031 | 0.064 | 0.002 | 0.002 | — | — | — | — | — | 81.857 | 1 |
| prompted | 0.275 | 0.302 | 0.155 | 0.432 | 0.334 | — | — | — | — | — | 31.008 | 1 |
| ft_closed | 0.450 ± 0.015 | 0.465 ± 0.012 | 0.121 ± 0.009 | 0.769 ± 0.029 | 0.640 ± 0.045 | — | — | — | — | — | 32.200 ± 0.697 | 3 |
| rag | 0.233 | 0.257 | 0.424 | 0.109 | 0.026 | 0.955 | 0.546 | 0.930 | 0.383 | 0.568 | 206.332 | 1 |
| rag_nf4 | 0.161 | 0.178 | 0.319 | 0.053 | 0.006 | 0.955 | 0.480 | 0.994 | 0.309 | 0.525 | 208.188 | 1 |
| rag_ft | 0.717 ± 0.009 | 0.735 ± 0.008 | 0.553 ± 0.035 | 0.897 ± 0.016 | 0.389 ± 0.037 | 0.955 ± 0.000 | 0.970 ± 0.003 | 0.993 ± 0.001 | 0.963 ± 0.003 | 0.915 ± 0.003 | 217.407 ± 1.966 | 3 |

### Paired bootstrap vs `rag` — from [`bootstrap.md`](reports/kaggle_t4/squad/bootstrap.md)

| variant | F1 | 95% CI | F1 - rag | 95% CI of diff |
|---|---|---|---|---|
| base | 0.0309 | [0.0263, 0.0359] | -0.2262 | [-0.2523, -0.1988] |
| prompted | 0.3020 | [0.2749, 0.3310] | +0.0448 | [+0.0055, +0.0832] |
| ft_closed | 0.4647 | [0.4349, 0.4934] | +0.2075 | [+0.1648, +0.2506] |
| rag | 0.2571 | [0.2298, 0.2829] | — | — |
| rag_nf4 | 0.1781 | [0.1557, 0.2032] | -0.0790 | [-0.1018, -0.0578] |
| rag_ft | 0.7355 | [0.7108, 0.7603] | +0.4783 | [+0.4450, +0.5116] |

The bootstrap resamples questions 1,000 times. For the fine-tuned variants, each question's F1 is averaged over the 3 seeds first.

### Retrieval ablation — from [`retrieval.md`](reports/kaggle_t4/squad/retrieval.md) (answerable questions only)

| chunker | method | val recall@5 | val mrr@10 | test recall@1 | test recall@5 | test mrr@10 | ms/query |
|---|---|---|---|---|---|---|---|
| paragraph | bm25 | 0.910 | 0.835 | 0.785 | 0.945 | 0.853 | 0.2 |
| paragraph | dense | 0.880 | 0.755 | 0.670 | 0.906 | 0.775 | 0.3 |
| paragraph | hybrid | 0.934 | 0.832 | 0.783 | 0.964 | 0.861 | 0.5 |
| paragraph | hybrid_rerank | 0.922 | 0.837 | 0.862 | 0.970 | 0.912 | 115.3 |
| window | bm25 | 0.904 | 0.816 | 0.751 | 0.923 | 0.822 | 0.2 |
| window | dense | 0.862 | 0.681 | 0.602 | 0.855 | 0.710 | 0.3 |
| **window** | **hybrid** (chosen) | **0.940** | 0.816 | 0.719 | 0.955 | 0.818 | 0.5 |
| window | hybrid_rerank | 0.826 | 0.613 | 0.509 | 0.840 | 0.648 | 54.0 |

Columns are excerpted from `retrieval.md`; recall@20 and the val ms/query column are in the file. ms/query is the test-set value. The chosen setup is recorded in [`retrieval_choice.json`](reports/kaggle_t4/squad/retrieval_choice.json).

### Outcome buckets — from [`error_analysis.md`](reports/kaggle_t4/squad/error_analysis.md) (share of all test questions, seed 0 for trained variants)

| bucket | base | prompted | ft_closed | rag | rag_nf4 | rag_ft |
|---|---|---|---|---|---|---|
| answerable: correct (F1>=0.5) | 0.002 | 0.079 | 0.059 | 0.208 | 0.159 | 0.264 |
| answerable: false abstain | 0.001 | 0.157 | 0.301 | 0.008 | 0.002 | 0.168 |
| answerable: retrieval miss | 0.000 | 0.000 | 0.000 | 0.018 | 0.019 | 0.019 |
| answerable: wrong span | 0.467 | 0.234 | 0.110 | 0.236 | 0.290 | 0.019 |
| unanswerable: abstained (correct) | 0.001 | 0.229 | 0.419 | 0.058 | 0.028 | 0.476 |
| unanswerable: answered (hallucination) | 0.529 | 0.301 | 0.111 | 0.472 | 0.502 | 0.054 |

### What the numbers say

1. **Retrieval was not the bottleneck; the reader was.** The chosen retriever puts the gold passage in the top 5 for 95.5% of answerable questions, and only 1.8% of test questions are retrieval misses. Plain RAG still answers 47.2% of the test set confidently when the true answer is "no answer". As a result its full-set F1 (0.257) is **below** closed-book prompting (0.302, paired CI of the difference [+0.006, +0.083]). Retrieval does raise answerable-only F1 (0.155 → 0.424). It also invites the model to extract *something* from the passages.
2. **The RAG fine-tune fixes abstention and citation together.** `rag_ft` reaches F1 0.735 ± 0.008 with low variance across seeds. Hallucinated answers to unanswerable questions fall from 47.2% to 5.4%. The cited passage contains the answer 96.3% of the time (plain RAG: 38.3%), and token-overlap faithfulness rises from 0.546 to 0.971.
3. **It is not free.** `rag_ft` wrongly abstains on 38.9% ± 3.7% of answerable questions, against 2.6% for plain RAG. The `p_drop_gold=0.2` training choice moved the model toward caution. Its answerable-only F1 is 0.553, which is good but not as good as the full-set number suggests, because 53% of the test set rewards abstaining.
4. **`ft_closed` mostly learned to abstain.** Its 0.465 full-set F1 comes from no-answer accuracy 0.769. Its answerable-only F1 is 0.121, below the untuned prompted model's 0.155: it abstains on 64% of answerable questions. Most of its F1 comes from abstaining, not from knowing answers.
5. **NF4 inference is worse here, and no faster.** With the same retrieval, a 4-bit reader loses 0.079 F1 (CI [-0.102, -0.058]) and takes 208 vs 206 ms per question on a T4. For a 1.5B model the dequantisation overhead cancels the memory savings without buying latency.
6. **The reranker hurts 100-word windows.** On paragraphs it is the best test setup (recall@1 0.862, MRR 0.912). On windows it drops val recall@1 from 0.719 to 0.467. One untested explanation is that the cross-encoder favours fragments that repeat query words over the window that holds the answer. It also costs 100–200× the latency (54–115 ms vs 0.5 ms per query). Validation chose window + hybrid. Paragraph + rerank would have been slightly better on test (recall@5 0.970 vs 0.955), but switching after looking at test would be test-set selection, so the choice stands.

**Training cost** (from `squad/ft_logs/`): 375 optimizer steps per seed (6,000 examples, effective batch 16, one epoch) on a T4. The closed-book adapter trains in about 14 min at 3.5 GB peak memory. The RAG adapter, with 5 passages per example, takes about 93 min at 11.8 GB.

Smoke-run outputs (0.5B model, 40 questions; a plumbing check, not a result) are in [`reports/kaggle_t4/smoke/`](reports/kaggle_t4/smoke/).

A run writes these files under `outputs/squad/`, and they are copied to `reports/kaggle_t4/squad/`:

| file | contents |
|---|---|
| `results.md` | mean ± std over seeds for every variant: EM, F1, answerable F1, no-answer accuracy, false abstain, context recall, faithfulness, citation rate, citation-supports-answer, citation-matches-gold, ms/question |
| `bootstrap.md` | per-question F1 with a 95% bootstrap CI, plus the paired CI of the difference against `rag` |
| `retrieval.md` | the ablation: val and test recall@{1,5,20}, MRR@10 and ms/query for 2 chunkers × 4 methods |
| `retrieval_choice.json` | which chunker/method won on validation, and why |
| `error_analysis.md` | outcome buckets (correct / wrong answer / wrongly answered unanswerable / false abstain) and failure examples |
| `predictions/*.jsonl` | every answer, its cited passage and the retrieved context, per variant and seed |

The tables above are copied from these files, never retyped. `predictions/` contains SQuAD questions and passages, so it stays under CC BY-SA 4.0 like the dataset.

## Metrics, defined

- **EM / F1** — SQuAD's official normalisation (lowercase, strip punctuation and articles) so numbers are comparable with the literature.
- **context_recall** — share of questions whose supporting passage appears in the 5 retrieved passages. Separates retrieval failure from generation failure.
- **faithfulness** — share of answers whose tokens are supported by the retrieved context (RAGAS-style, computed with overlap, not an LLM judge — no API cost, but stricter in what it can claim).
- **cite_rate** — share of answers that name a passage id; **cite_supports_answer** — that passage actually contains the answer span.
- **false_abstain** — share of *answerable* questions the model refused.

## Limitations

- One reader model (Qwen2.5-1.5B-Instruct) and one retriever family (BGE-small + BGE-reranker); the ranking of RAG vs fine-tune may not transfer to a 7B+ reader.
- Faithfulness by token overlap is a proxy; a model that paraphrases correctly can be scored as unfaithful.
- SQuAD passages are short Wikipedia paragraphs, so "chunking" here is easier than in a real corpus of PDFs.
- The fine-tune sees 6,000 examples for one epoch — enough to change behaviour, not to claim domain adaptation.
- The untuned variants (`base`, `prompted`, `rag`, `rag_nf4`) are single greedy runs, so they have no seed spread. Their uncertainty is the bootstrap CI over questions.
- `base` gets the bare question with no answer-format instruction. Its near-zero F1 mostly measures verbose replies against short SQuAD spans, not missing knowledge.
- `rag_ft`'s 38.9% false-abstain rate is a real cost that the full-set F1 hides; `p_drop_gold` was not swept.
- The outcome buckets and failure examples use seed 0 of each trained variant only.
- Licence: SQuAD is CC BY-SA 4.0 (share-alike) and Qwen2.5 has its own licence; check both before redistributing a fine-tuned adapter.

## Ethics and responsible use

- QA over retrieved text can surface whichever passage ranks highest; the citation field is what makes an answer auditable, so it is measured, not decorative.
- Abstention is measured as a rate, because an assistant that refuses everything trivially scores 100% on unanswerable questions.
- The base model can still produce confident text that the context does not support; `faithfulness` exists to make that visible rather than hidden.

## Future work

- Swap BGE for a stronger retriever and report the delta on the same split.
- Add a real hallucination judge (an LLM) alongside the overlap metric and report both.
- Replace the served sentence-level reader with a trained span extractor (a small CPU-friendly model),
  so the service can return an extracted answer instead of a quoted sentence — and re-measure a gate on
  it, since the retrieval-strength gate measured here is only weakly discriminative.
