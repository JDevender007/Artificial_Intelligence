# Error analysis (seed 0, k=20)

## Hit rate of test positives by item popularity

Share of (user, liked test item) pairs found in the user's top-k, split by whether the item is a head item (top 10% by train positives), a tail item, or cold (no train ratings).

| model | head | tail (seen in train) | cold item |
|---|---|---|---|
| popularity | 0.161 (25607) | 0.000 (28795) | 0.000 (50) |
| bpr_mf | 0.157 (25607) | 0.005 (28795) | 0.000 (50) |
| two_tower | 0.119 (25607) | 0.014 (28795) | 0.040 (50) |
| two_tower_pp | 0.172 (25607) | 0.000 (28795) | 0.000 (50) |
| two_tower_shared | 0.113 (25607) | 0.015 (28795) | 0.000 (50) |
| two_tower_nofeat | 0.113 (25607) | 0.009 (28795) | 0.000 (50) |
| two_tower_nologq | 0.032 (25607) | 0.026 (28795) | 0.020 (50) |
| two_tower_inbatch | 0.128 (25607) | 0.009 (28795) | 0.020 (50) |

(counts in brackets are the number of pairs)
