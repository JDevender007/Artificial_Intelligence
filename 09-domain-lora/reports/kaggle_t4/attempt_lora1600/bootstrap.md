# Paired bootstrap over prompts (per-prompt metric averaged over seeds first)

| comparison | metric | diff | 95% CI | P(diff <= 0) | prompts |
|---|---|---|---|---|---|
| lora_r16@1600 - base | clip_score | +0.8498 | [+0.6322, +1.0890] | 0.000 | 200 |
| lora_r16@1600 - base | top1 | -0.0183 | [-0.0367, -0.0000] | 0.980 | 200 |
| lora_r16@1600 - base | top5 | -0.0567 | [-0.0883, -0.0250] | 1.000 | 200 |
| lora_r16@1600 - base | mem_sim | +0.0496 | [+0.0451, +0.0547] | 0.000 | 200 |
| lora_r16@1600 - lora_r16@400 | clip_score | -0.3936 | [-0.5526, -0.2376] | 1.000 | 200 |
| lora_r16@1600 - lora_r16@400 | top1 | -0.0017 | [-0.0183, +0.0150] | 0.612 | 200 |
| lora_r16@1600 - lora_r16@400 | top5 | -0.0100 | [-0.0317, +0.0117] | 0.822 | 200 |
| lora_r16@1600 - lora_r16@400 | mem_sim | +0.0113 | [+0.0085, +0.0144] | 0.000 | 200 |

Prompts are resampled with replacement (2.5/97.5 percentiles). Base and LoRA images for the same prompt and seed share their initial noise, so the comparison is paired.
