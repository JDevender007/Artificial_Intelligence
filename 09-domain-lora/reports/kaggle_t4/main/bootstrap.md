# Paired bootstrap over prompts (per-prompt metric averaged over seeds first)

| comparison | metric | diff | 95% CI | P(diff <= 0) | prompts |
|---|---|---|---|---|---|
| lora_r16@800 - base | clip_score | +1.0652 | [+0.8340, +1.3056] | 0.000 | 200 |
| lora_r16@800 - base | top1 | -0.0100 | [-0.0317, +0.0117] | 0.815 | 200 |
| lora_r16@800 - base | top5 | -0.0483 | [-0.0867, -0.0117] | 0.995 | 200 |
| lora_r16@800 - base | mem_sim | +0.0443 | [+0.0401, +0.0489] | 0.000 | 200 |
| lora_r16@800 - lora_r16@400 | clip_score | -0.2460 | [-0.3706, -0.1177] | 1.000 | 200 |
| lora_r16@800 - lora_r16@400 | top1 | +0.0017 | [-0.0117, +0.0167] | 0.432 | 200 |
| lora_r16@800 - lora_r16@400 | top5 | -0.0133 | [-0.0317, +0.0050] | 0.910 | 200 |
| lora_r16@800 - lora_r16@400 | mem_sim | +0.0062 | [+0.0040, +0.0084] | 0.000 | 200 |

Prompts are resampled with replacement (2.5/97.5 percentiles). Base and LoRA images for the same prompt and seed share their initial noise, so the comparison is paired.
