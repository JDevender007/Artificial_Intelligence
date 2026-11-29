### val (answerable questions, n=19)

| chunker | method | chunks | recall@1 | recall@5 | recall@20 | mrr@10 | ms_per_query |
|---|---|---|---|---|---|---|---|
| paragraph | bm25 | 1204 | 0.947 | 1.000 | 1.000 | 0.965 | 0.6 |
| paragraph | dense | 1204 | 0.737 | 0.895 | 0.895 | 0.791 | 1.1 |
| paragraph | hybrid | 1204 | 0.842 | 0.895 | 1.000 | 0.877 | 1.3 |
| paragraph | hybrid_rerank | 1204 | 1.000 | 1.000 | 1.000 | 1.000 | 108.0 |
| window | bm25 | 2038 | 0.789 | 0.947 | 0.947 | 0.868 | 0.3 |
| window | dense | 2038 | 0.526 | 0.842 | 0.947 | 0.637 | 0.7 |
| window | hybrid | 2038 | 0.684 | 0.895 | 1.000 | 0.794 | 1.5 |
| window | hybrid_rerank | 2038 | 0.579 | 1.000 | 1.000 | 0.734 | 51.9 |

### test (answerable questions, n=31)

| chunker | method | chunks | recall@1 | recall@5 | recall@20 | mrr@10 | ms_per_query |
|---|---|---|---|---|---|---|---|
| paragraph | bm25 | 1204 | 0.839 | 0.968 | 0.968 | 0.903 | 0.2 |
| paragraph | dense | 1204 | 0.742 | 0.968 | 1.000 | 0.842 | 0.5 |
| paragraph | hybrid | 1204 | 0.871 | 0.968 | 1.000 | 0.914 | 1.1 |
| paragraph | hybrid_rerank | 1204 | 0.903 | 1.000 | 1.000 | 0.952 | 104.7 |
| window | bm25 | 2038 | 0.710 | 0.968 | 0.968 | 0.790 | 0.2 |
| window | dense | 2038 | 0.516 | 0.806 | 0.968 | 0.632 | 0.5 |
| window | hybrid | 2038 | 0.710 | 0.968 | 1.000 | 0.806 | 1.2 |
| window | hybrid_rerank | 2038 | 0.548 | 0.774 | 1.000 | 0.666 | 52.6 |
