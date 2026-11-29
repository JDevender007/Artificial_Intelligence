# Results: mean ± std over seeds (200 images per run, one per held-out species caption)

| variant | fid | kid_x1000 | clip_score | top1 | top5 | mem_max_sim | mem_frac_ge_095 | sd_nsfw_rate | clip_flag_rate | gen_s_per_img | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 103.663 ± 2.738 | 48.508 ± 2.670 | 31.961 ± 0.175 | 0.045 ± 0.005 | 0.140 ± 0.020 | 0.899 ± 0.001 | 0.015 ± 0.009 | 0.000 ± 0.000 | 0.003 ± 0.006 | 3.773 ± 0.014 | 3 |
| lora_r8@400 | 61.723 ± 2.265 | 23.843 ± 1.840 | 33.443 ± 0.152 | 0.033 ± 0.003 | 0.107 ± 0.010 | 0.934 ± 0.002 | 0.345 ± 0.045 | 0.003 ± 0.006 | 0.005 ± 0.009 | 3.980 ± 0.001 | 3 |
| lora_r8@800 | 57.812 ± 4.013 | 19.921 ± 3.197 | 33.294 ± 0.171 | 0.033 ± 0.013 | 0.110 ± 0.005 | 0.939 ± 0.002 | 0.432 ± 0.029 | 0.003 ± 0.006 | 0.007 ± 0.008 | 3.984 ± 0.001 | 3 |

## Reference: real held-out images

| reference | fid | kid_x1000 | clip_score | top1 | top5 | mem_max_sim | mem_frac_ge_095 | clip_flag_rate |
|---|---|---|---|---|---|---|---|---|
| real test vs real train subset (floor) | 25.684 | -0.075 | 31.854 | 0.020 | 0.100 | 0.978 | 0.955 | 0.000 |

* fid / kid_x1000: against the held-out real images (lower is better). With only 200 images FID is biased upward; compare variants with each other and with the real-vs-real floor, not with published FIDs. KID is unbiased at small n.
* clip_score: 100 * cos(image, caption) with CLIP ViT-B/16. top1/top5: the image retrieves its own species name among all held-out species (chance = 1/n and 5/n).
* mem_max_sim: mean over images of the max CLIP cosine to any training image; mem_frac_ge_095: share of images with a near-copy (>= 0.95) in the training set. The real held-out images give the natural level.
* sd_nsfw_rate: images blacked out by the SD safety checker; clip_flag_rate: images flagged by the CLIP concept filter. All prompts are benign, so both are false-positive rates.
