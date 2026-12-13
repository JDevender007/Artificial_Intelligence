| model | device | batch | ms/text | batch p50 ms | batch p95 ms | texts/s |
|---|---|---|---|---|---|---|
| tfidf_lr | cpu | 1 | 10.949 | 10.89 | 12.15 | 91 |
| tfidf_lr | cpu | 32 | 0.485 | 15.30 | 16.43 | 2062 |
| distilbert | cpu | 1 | 30.428 | 29.79 | 36.02 | 33 |
| distilbert | cpu | 32 | 13.073 | 361.73 | 674.78 | 76 |
| distilbert | cuda | 1 | 5.706 | 5.58 | 6.41 | 175 |
| distilbert | cuda | 32 | 0.356 | 10.66 | 15.40 | 2808 |
| distilbert_cw | cpu | 1 | 30.594 | 30.12 | 37.61 | 33 |
| distilbert_cw | cpu | 32 | 13.371 | 370.29 | 692.44 | 75 |
| distilbert_cw | cuda | 1 | 6.040 | 5.80 | 7.43 | 166 |
| distilbert_cw | cuda | 32 | 0.384 | 11.64 | 17.00 | 2603 |

CPU logical cores visible: [4]. Batch-1 p95 is per-request latency.