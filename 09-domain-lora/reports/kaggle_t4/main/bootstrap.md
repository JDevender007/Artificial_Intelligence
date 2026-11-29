# Paired bootstrap over prompts (per-prompt metric averaged over seeds first)

| comparison | metric | diff | 95% CI | P(diff <= 0) | prompts |
|---|---|---|---|---|---|
| lora_r8@800 - base | clip_score | +1.3330 | [+1.1088, +1.5627] | 0.000 | 200 |
| lora_r8@800 - base | top1 | -0.0117 | [-0.0284, +0.0050] | 0.900 | 200 |
| lora_r8@800 - base | top5 | -0.0300 | [-0.0600, +0.0000] | 0.974 | 200 |
| lora_r8@800 - base | mem_sim | +0.0401 | [+0.0361, +0.0444] | 0.000 | 200 |
| lora_r8@800 - lora_r8@400 | clip_score | -0.1487 | [-0.2597, -0.0298] | 0.995 | 200 |
| lora_r8@800 - lora_r8@400 | top1 | +0.0000 | [-0.0133, +0.0133] | 0.488 | 200 |
| lora_r8@800 - lora_r8@400 | top5 | +0.0033 | [-0.0150, +0.0217] | 0.388 | 200 |
| lora_r8@800 - lora_r8@400 | mem_sim | +0.0047 | [+0.0029, +0.0066] | 0.000 | 200 |

Prompts are resampled with replacement (2.5/97.5 percentiles). Base and LoRA images for the same prompt and seed share their initial noise, so the comparison is paired.
