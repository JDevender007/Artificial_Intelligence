# Retrieval index (two_tower_pp seed 0, 3883 items, dim 64, 1188 test users, k=20)

recall_vs_exact = overlap of raw top-20 with exact search (before seen-item filtering); latency = one query at a time on this machine's CPU.

| index | recall_vs_exact | p50_ms | p95_ms | build_s |
|---|---|---|---|---|
| numpy | 1.0000 | 0.1234 | 0.1685 | 0.0000 |
| flat | 1.0000 | 0.0689 | 0.1590 | 0.0003 |
| hnsw(ef=16) | 0.9456 | 0.0219 | 0.0332 | 0.3994 |
| hnsw(ef=32) | 0.9906 | 0.0300 | 0.0435 | 0.4001 |
| hnsw(ef=64) | 0.9991 | 0.0386 | 0.0576 | 0.3979 |
| hnsw(ef=128) | 0.9999 | 0.0626 | 0.0872 | 0.4028 |
