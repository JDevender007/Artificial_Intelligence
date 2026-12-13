| model | device | batch | ms/text | batch p50 ms | batch p95 ms | texts/s |
|---|---|---|---|---|---|---|
| tfidf_lr | cpu | 1 | 9.418 | 9.25 | 10.30 | 106 |
| tfidf_lr | cpu | 32 | 0.427 | 13.29 | 15.04 | 2343 |
| distilbert | cpu | 1 | 30.482 | 29.84 | 37.73 | 33 |
| distilbert | cpu | 32 | 14.109 | 388.35 | 748.10 | 71 |
| distilbert | cuda | 1 | 6.284 | 6.21 | 7.10 | 159 |
| distilbert | cuda | 32 | 0.405 | 12.07 | 18.36 | 2472 |
| distilbert_cw | cpu | 1 | 30.325 | 29.71 | 37.27 | 33 |
| distilbert_cw | cpu | 32 | 12.805 | 352.64 | 662.41 | 78 |
| distilbert_cw | cuda | 1 | 5.839 | 5.65 | 6.80 | 171 |
| distilbert_cw | cuda | 32 | 0.354 | 10.97 | 15.11 | 2826 |

CPU logical cores visible: [4]. Batch-1 p95 is per-request latency.