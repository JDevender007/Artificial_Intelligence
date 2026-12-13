# Model card — `openbook-qa` retrieval service

This service answers a question by **retrieving a passage from a fixed corpus and quoting one sentence
from it**. It is the retrieval half of [`07-openbook-qa`](../README.md), the half a clean checkout can
rebuild without a GPU. It is **not** the fine-tuned Qwen2.5-1.5B reader from the report; nothing here
reaches the report's F1 of 0.735.

Every number in this card was measured by `scripts/export_model.py` through the same class the API
calls (`ragqa.serving.RagService`), on this machine, and written to `artifacts/metrics.json`. The
committed report numbers are copied in beside them, unedited.

## What is served

| | |
|---|---|
| Model | Okapi BM25 over `window` chunks (100 whitespace tokens, 25 overlap) of the 35 SQuAD 2.0 dev articles |
| Corpus | the same 2,038 chunks the committed retrieval table indexes; the chunker and window come from `reports/kaggle_t4/squad/retrieval_choice.json` |
| Reader | `ExtractiveReader`: the sentence of the best-overlapping passage that shares the most content words with the question |
| Confidence gate | answer only if the best passage's `standout` statistic (sigmas above the rest of its pool) is ≥ **2.95** |
| Artifact | 5 JSON files, 1.47 MB (`artifacts/`), rebuilt by one command, no checkpoint |
| Latency | 1.5 ms per retrieval, 2.3 ms per full answer request (single CPU core, measured through the API code path) |

Version string: `<git sha>-<artifact timestamp>`, e.g. `adfac01-20261213T123341Z`, returned by
`/ready`, `/model` and the `x-model-version` header.

### What is *not* served

| Not served | Why | Where it is reported |
|---|---|---|
| `rag_ft` (QLoRA fine-tune of Qwen2.5-1.5B) | the base weights (3 GB) and the adapter are not in git, and a CPU image cannot run them | `results.md`: F1 0.735 ± 0.008 |
| dense / hybrid retrieval | needs BGE-small weights (a download the image does not carry) | `retrieval.md`: hybrid is +0.036 recall@5 over BM25 on validation |
| the cross-encoder reranker | same, plus 54–115 ms/query | `retrieval.md`: it lost on windows |
| answer *generation* | not reproducible, not licensed to redistribute here | — |

## Served vs committed retrieval

The served retriever reproduces the committed `window + bm25` row to every published digit. That is the
point of serving this half: it is the one row a clean checkout can rebuild exactly.

| split | recall@1 | recall@5 | recall@20 | MRR@10 | ms/query | n |
|---|---|---|---|---|---|---|
| validation, served | 0.754 | 0.904 | 0.946 | 0.816 | 1.61 | 167 |
| validation, committed | 0.754 | 0.904 | 0.946 | 0.816 | 0.1 | 167 |
| test, served | 0.751 | 0.923 | 0.972 | 0.822 | 1.53 | 470 |
| test, committed | 0.751 | 0.923 | 0.972 | 0.822 | 0.2 | 470 |

Answerable questions only, as in the report. Served latency is higher because it is timed through
`RagService.retrieve` (which rebuilds the passage objects, rounds scores and sorts stably) on this
machine; the report timed the bare retriever on a T4.

## The confidence gate — and its honest negative

`standout` is `(best − mean of the top 20) / sd of the top 20`. It is query-relative, so a long
question does not get a high score for being long. The threshold is chosen on **validation only**,
maximising balanced accuracy of "answer vs refuse" subject to keeping at least 85% of answerable
questions answered. It is measured once on test.

| | value |
|---|---|
| threshold | 2.95 |
| validation balanced accuracy | 0.625 |
| test: answerable questions answered | 0.815 |
| test: out-of-corpus questions refused | 0.370 |
| test balanced accuracy vs out-of-corpus | 0.592 |
| test: SQuAD-unanswerable questions refused | 0.194 |
| test balanced accuracy vs SQuAD-unanswerable | 0.505 |

Two things to read off that table, both of them negatives:

1. **Lexical retrieval strength is a weak answerability signal at best.** Refusing 37% of questions
   whose answers genuinely are not in the corpus costs 18% of answerable questions: balanced accuracy
   0.59, not 0.9. The measured curve is in `metrics.json` under `gate.curve`: on test, 0.635 at 71%
   coverage and 0.653 at 62% coverage. Better — but at the price of refusing a third of the questions
   the corpus *can* answer. Lexical overlap measures topicality, not whether an answer exists.
2. **It does almost nothing for SQuAD 2.0's own unanswerables** (19% refused, and the balanced accuracy
   of 0.505 is chance). Those questions are *written* to look answerable, using the same entities as
   the answerable ones; the report's whole point is that this discrimination needs a trained reader
   with cross-attention, not a retriever score. The served gate is therefore calibrated for a different
   job — "is this question about this corpus at all?" — and that is what the out-of-corpus column
   measures.

The gate is a heuristic threshold on a unitless statistic, not a calibrated probability. The response
says so (`threshold`, `standout`, and a `reason` string on every abstention).

## The reader — what the quotes are worth

A sentence-level extractive baseline, deterministic, no weights:

| metric (test, answerable) | value |
|---|---|
| EM | 0.000 |
| F1 | 0.197 |
| quote contains a gold answer | 0.636 |
| F1 on the full test set, gate applied | 0.184 |
| `rag_ft` F1 on the full test set, for comparison | 0.735 |

EM is 0.000 **by construction**: a quoted sentence is never token-identical to a 3–4 word SQuAD span,
and EM is an exact-match metric. F1 is the informative number, and the "quote contains a gold answer"
rate (0.636) says what the reader is actually good for: pointing at the right sentence, not extracting
the span from it. The full-set F1 of 0.184 is 0.013 *below* the ungated reader (0.197), because
abstaining on an unanswerable question earns no F1 under SQuAD's definition while abstaining on an
answerable one always costs some — the gate's value is in what it refuses, not in this score.

Do not present a quoted sentence as an extracted answer. It is evidence with a citation, and the
citation names a passage the quote genuinely came from (tested).

## Limits

- One corpus (SQuAD dev), one retriever (BM25), one chunker (window). A different corpus changes
  everything except the code.
- k is capped at 20 and questions at 500 characters; a request with 9 questions is rejected (batch 8).
- The gate refuses by *retrieval strength*, so a short, on-topic question about a rare term can be
  refused while a long, off-topic one is answered. Measured above, not hidden.
- No stemming or lemmatisation beyond the tokenizer in `ragqa.text`; BM25 here is the Lucene IDF form.
- `/predict` is synchronous and CPU-bound; throughput is one core. It is sized for interactive QA, not
  bulk indexing.

## Data, licence, privacy

- **Corpus text:** SQuAD 2.0 dev set, **CC BY-SA 4.0** (Rajpurkar, Jia & Liang, 2018). The artifact
  redistributes Wikipedia text under that licence; keep the attribution if you republish it. The
  questions used to measure the gate come from the SQuAD **train** split, also CC BY-SA 4.0.
- **Model weights:** none are shipped. The report's reader is Qwen2.5-1.5B-Instruct plus a QLoRA
  adapter, each under its own licence; neither is redistributed here.
- **Privacy:** the service logs request id, status, duration, question *count*, the abstain flags and
  the standout values — never the question text, the retrieved passages or the answer. Queries in a
  real deployment are user content; this is the minimum needed to operate.
- **No training data leaves the machine**, and the exporter downloads only the two public SQuAD JSON
  files.

## Intended use

Question answering over a known, fixed, English document set where **showing the passage matters more
than fluent wording**: documentation search, compliance lookup, evidence retrieval for a human. The
citation and the abstention are the product; the sentence is a pointer.

Out of scope: open-domain QA, any claim that answers are extracted spans, any use where a refused
question is unacceptable, multilingual corpora, and anything relying on the report's 0.735 F1 — that
number belongs to a model this service does not run.

## Reproduction

```bash
python scripts/export_model.py --config configs/serve.yaml   # downloads SQuAD, writes artifacts/, measures it
uvicorn ragqa.api:app                                        # reads RAGQA_ARTIFACT (default artifacts/)
python -m pytest -q --cov=ragqa                             # 44 tests, synthetic corpus, no download
```

The export is deterministic given the two SQuAD files and `split_seed: 0`; re-running it rewrites
`metrics.json` from the same corpus, so the served numbers can be re-derived rather than trusted.
