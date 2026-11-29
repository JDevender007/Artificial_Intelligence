# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/09-domain-lora` (monorepo). Standalone name if split out: `domain-lora`

**Resume bullet** (numbers from `reports/kaggle_t4/main/results.md` and `bootstrap.md`)
- Fine-tuned Stable Diffusion 1.5 with LoRA (1.6M params, 15 min on a free T4) on 1,000 CC0 Smithsonian specimen photos and evaluated it against 200 held-out species: KID×1000 48.5 → 19.9 and FID 103.7 → 57.8 (real-vs-real floor 25.7), CLIP score +1.33 (paired 95% CI [1.11, 1.56]) over 3 seeds with shared noise per prompt. Showed that a CLIP near-copy memorisation check saturates in this domain (real held-out photos score 0.955) instead of reporting it as a pass, and shipped a layered safety filter with 0/1,000 false blocks on real captions.

**LinkedIn post (draft)**
> Everyone posts the pretty grid. The questions that matter for a diffusion fine-tune are: did it actually get better, did it memorise the training set, and does the safety filter work?
>
> I trained a LoRA on 1,000 public-domain museum butterfly specimens (Smithsonian Open Access, CC0) and evaluated it three ways:
> - KID against 200 held-out species, with a **real-vs-real floor** as the scale — published FID numbers are meaningless at n=200 and I refuse to quote them
> - memorisation measured as CLIP similarity to the nearest training image, reported as both a max and the share of near-copies
> - a safety stack with the false-positive rate on benign prompts, because an unfalsifiable filter is decoration
>
> Same starting noise for every variant, 3 seeds, and the 400-step checkpoint kept next to the 800-step one so the step budget is an ablation, not a story. [repo link]

Results to quote in the post: KID×1000 48.5 → 19.9 against a real-vs-real floor of ≈0, CLIP score +1.33, and the honest negative: species retrieval did not improve, and the CLIP memorisation threshold flags even real photos of *other* species, so it cannot certify "no copying" here.
