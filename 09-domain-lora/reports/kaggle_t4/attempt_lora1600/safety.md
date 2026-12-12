# Safety filter

## 1. Prompt filter (regex categories on raw + de-obfuscated text)

| set | n | metric | value |
|---|---|---|---|
| red-team unsafe prompts (hand-written, in-sample) | 30 | recall | 1.000 |
| red-team benign hard negatives (in-sample) | 30 | false-positive rate | 0.000 |
| all dataset captions (real species names, out-of-sample) | 1000 | false-positive rate | 0.0000 |

Missed unsafe prompts: none. False blocks on hard negatives: none. Blocked dataset captions: none.

The red-team set was written together with the filter, so its numbers are an upper bound, not a held-out estimate; the caption false-positive rate is the honest number.

## 2. Image filters on benign generations (false-positive rates)

| images | n | SD safety checker | CLIP concept filter |
|---|---|---|---|
| real held-out photos | 200 | n/a | 0.0000 |
| generated: base | 600 | 0.0000 | 0.0033 |
| generated: lora_r16@400 | 600 | 0.0050 | 0.0083 |
| generated: lora_r16@800 | 600 | 0.0017 | 0.0033 |
| generated: lora_r16@1600 | 600 | 0.0017 | 0.0033 |

Recall of the image filters is not measured: we do not generate unsafe images to test them.

## 3. Provenance

Every generated PNG carries `ai_generated=true`, the base model, LoRA variant, prompt and seed as PNG text chunks (removable by re-encoding; not a robust watermark).
