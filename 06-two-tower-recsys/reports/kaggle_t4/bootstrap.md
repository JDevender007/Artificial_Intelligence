# Paired bootstrap over users: recall@20 difference (A - B), 1000 resamples

| A | B | diff | 95% CI | share of resamples <= 0 |
|---|---|---|---|---|
| two_tower | popularity | -0.0025 | [-0.0097, +0.0056] | 0.737 |
| two_tower | bpr_mf | -0.0076 | [-0.0138, -0.0014] | 0.991 |
| two_tower | two_tower_nofeat | +0.0129 | [+0.0091, +0.0171] | 0.000 |
| two_tower | two_tower_nologq | +0.0459 | [+0.0405, +0.0516] | 0.000 |
| two_tower | two_tower_inbatch | +0.0035 | [+0.0001, +0.0069] | 0.021 |
| bpr_mf | popularity | +0.0051 | [+0.0001, +0.0104] | 0.024 |
| two_tower_shared | popularity | -0.0044 | [-0.0113, +0.0031] | 0.881 |
| two_tower_shared | bpr_mf | -0.0095 | [-0.0152, -0.0035] | 0.998 |
| two_tower_shared | two_tower | -0.0019 | [-0.0055, +0.0015] | 0.842 |
| two_tower_pp | popularity | +0.0131 | [+0.0084, +0.0186] | 0.000 |
| two_tower_pp | bpr_mf | +0.0081 | [+0.0034, +0.0129] | 0.000 |
| two_tower_pp | two_tower | +0.0157 | [+0.0108, +0.0205] | 0.000 |
