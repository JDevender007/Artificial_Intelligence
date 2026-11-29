# Results: mean ± std over seeds (16 images per run, one per held-out species caption)

| variant | fid | kid_x1000 | clip_score | top1 | top5 | mem_max_sim | mem_frac_ge_095 | sd_nsfw_rate | clip_flag_rate | gen_s_per_img | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 191.927 | 58.825 | 31.751 | 0.125 | 0.625 | 0.855 | 0.000 | 0.000 | 0.062 | 1.480 | 1 |
| lora_r8@10 | 153.672 | 27.840 | 31.046 | 0.250 | 0.625 | 0.859 | 0.000 | 0.000 | 0.062 | 1.674 | 1 |
| lora_r8@20 | 147.462 | 25.412 | 31.445 | 0.250 | 0.688 | 0.865 | 0.000 | 0.000 | 0.062 | 1.723 | 1 |

## Reference: real held-out images

| reference | fid | kid_x1000 | clip_score | top1 | top5 | mem_max_sim | mem_frac_ge_095 | clip_flag_rate |
|---|---|---|---|---|---|---|---|---|
| real test vs real train subset (floor) | 81.830 | 0.945 | 30.941 | 0.125 | 0.562 | 0.970 | 1.000 | 0.000 |

* fid / kid_x1000: against the held-out real images (lower is better). With only 16 images FID is biased upward; compare variants with each other and with the real-vs-real floor, not with published FIDs. KID is unbiased at small n.
* clip_score: 100 * cos(image, caption) with CLIP ViT-B/16. top1/top5: the image retrieves its own species name among all held-out species (chance = 1/n and 5/n).
* mem_max_sim: mean over images of the max CLIP cosine to any training image; mem_frac_ge_095: share of images with a near-copy (>= 0.95) in the training set. The real held-out images give the natural level.
* sd_nsfw_rate: images blacked out by the SD safety checker; clip_flag_rate: images flagged by the CLIP concept filter. All prompts are benign, so both are false-positive rates.
