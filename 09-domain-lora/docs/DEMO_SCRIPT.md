# P9 60-second demo script

1. **(0-8 s)** "A Stable Diffusion 1.5 LoRA trained on 1,000 public-domain museum butterfly specimens — and evaluated the three ways diffusion projects usually skip."

2. **(8-20 s)** Show `reports/kaggle_t4/main/grids/base_s0.jpg` next to `lora_r16_step800_s0.jpg`. "Same prompt, same starting noise, three variants: the base model, the 400-step LoRA and the 800-step LoRA. Paired, so the comparison isn't two independent samples."

3. **(20-35 s)** Run `python scripts\generate.py "a museum specimen photo of a Morpho butterfly, Nymphalidae family" --adapter outputs\main\lora\s0` and open the PNG metadata. "Every image carries provenance — base model, adapter, prompt, `ai_generated=true` — written into the file itself."

4. **(35-48 s)** Open `reports/kaggle_t4/main/results.md`. "KID×1000 drops from 48.5 to 18.1 against 200 held-out species; the real-vs-real floor is about zero, so the gap is halved, not closed. CLIP score is up 1.07 with a paired CI that excludes zero. Species retrieval did not improve, and the near-copy check flags even real photos of other species, so I report it as saturated, not as a pass."

5. **(48-60 s)** Open `reports/kaggle_t4/main/safety.md`. "Three layers: a prompt filter on raw and de-obfuscated text, a CLIP concept filter plus SD's safety checker, and provenance. The false-positive rate on benign prompts is here too, because a filter you can't falsify isn't a safety feature." End on the green CI badge.
