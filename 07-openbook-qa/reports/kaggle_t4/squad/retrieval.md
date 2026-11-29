### val (answerable questions, n=167)

| chunker | method | chunks | recall@1 | recall@5 | recall@20 | mrr@10 | ms_per_query |
|---|---|---|---|---|---|---|---|
| paragraph | bm25 | 1204 | 0.778 | 0.910 | 0.946 | 0.835 | 0.2 |
| paragraph | dense | 1204 | 0.653 | 0.880 | 0.970 | 0.755 | 0.3 |
| paragraph | hybrid | 1204 | 0.760 | 0.934 | 0.976 | 0.832 | 0.8 |
| paragraph | hybrid_rerank | 1204 | 0.766 | 0.922 | 0.976 | 0.837 | 106.1 |
| window | bm25 | 2038 | 0.754 | 0.904 | 0.946 | 0.816 | 0.2 |
| window | dense | 2038 | 0.563 | 0.862 | 0.964 | 0.681 | 0.3 |
| window | hybrid | 2038 | 0.719 | 0.940 | 0.976 | 0.816 | 0.7 |
| window | hybrid_rerank | 2038 | 0.467 | 0.826 | 0.976 | 0.613 | 54.1 |

### test (answerable questions, n=470)

| chunker | method | chunks | recall@1 | recall@5 | recall@20 | mrr@10 | ms_per_query |
|---|---|---|---|---|---|---|---|
| paragraph | bm25 | 1204 | 0.785 | 0.945 | 0.979 | 0.853 | 0.2 |
| paragraph | dense | 1204 | 0.670 | 0.906 | 0.966 | 0.775 | 0.3 |
| paragraph | hybrid | 1204 | 0.783 | 0.964 | 0.994 | 0.861 | 0.5 |
| paragraph | hybrid_rerank | 1204 | 0.862 | 0.970 | 0.994 | 0.912 | 115.3 |
| window | bm25 | 2038 | 0.751 | 0.923 | 0.972 | 0.822 | 0.2 |
| window | dense | 2038 | 0.602 | 0.855 | 0.955 | 0.710 | 0.3 |
| window | hybrid | 2038 | 0.719 | 0.955 | 0.985 | 0.818 | 0.5 |
| window | hybrid_rerank | 2038 | 0.509 | 0.840 | 0.985 | 0.648 | 54.0 |
