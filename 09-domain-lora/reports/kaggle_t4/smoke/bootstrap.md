# Paired bootstrap over prompts (per-prompt metric averaged over seeds first)

| comparison | metric | diff | 95% CI | P(diff <= 0) | prompts |
|---|---|---|---|---|---|
| lora_r8@20 - base | clip_score | -0.3060 | [-0.7008, +0.1769] | 0.905 | 16 |
| lora_r8@20 - base | top1 | +0.1250 | [+0.0000, +0.3125] | 0.130 | 16 |
| lora_r8@20 - base | top5 | +0.0625 | [+0.0000, +0.1875] | 0.410 | 16 |
| lora_r8@20 - base | mem_sim | +0.0099 | [+0.0036, +0.0167] | 0.005 | 16 |
| lora_r8@20 - lora_r8@10 | clip_score | +0.3993 | [+0.0773, +0.7298] | 0.000 | 16 |
| lora_r8@20 - lora_r8@10 | top1 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 16 |
| lora_r8@20 - lora_r8@10 | top5 | +0.0625 | [+0.0000, +0.1875] | 0.330 | 16 |
| lora_r8@20 - lora_r8@10 | mem_sim | +0.0055 | [+0.0016, +0.0097] | 0.005 | 16 |

Prompts are resampled with replacement (2.5/97.5 percentiles). Base and LoRA images for the same prompt and seed share their initial noise, so the comparison is paired.
