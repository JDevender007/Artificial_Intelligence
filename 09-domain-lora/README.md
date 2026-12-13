# Diffusion LoRA on museum specimens: KID, memorisation, safety

![CI](https://github.com/JDevender007/Artificial_Intelligence/actions/workflows/p9-ci.yml/badge.svg)

Fine-tune Stable Diffusion 1.5 with LoRA on 1,000 CC0 museum specimen photos of butterflies, then answer the questions a diffusion project is usually allowed to skip: **did the fine-tune actually improve anything measurable, did it memorise the training images, and does the safety filter work?**

> **Status:** complete. The full run (`configs/main.yaml`, 3 seeds, Kaggle T4) passed `--check`; every number below is copied from [`reports/kaggle_t4/main/`](reports/kaggle_t4/main/), except the reverted 1600-step attempt, which says so and comes from [`reports/kaggle_t4/attempt_lora1600/`](reports/kaggle_t4/attempt_lora1600/).

**Headline:** the LoRA halves the distance to real held-out specimens (KID×1000 48.5 ± 2.7 → 18.1 ± 1.3, FID 103.7 → 55.0, real-vs-real floor 25.7) and raises CLIP score by +1.07 (paired 95% CI [+0.83, +1.31]). It does **not** make the species more identifiable — top-5 retrieval falls by 0.05 with a CI that excludes 0 — and it moves images measurably closer to the training set, which the near-copy threshold cannot tell apart from simply learning the domain (see [Results](#results)).

## Problem and success criteria

| | |
|---|---|
| Task | Text-to-image fine-tuning of SD 1.5 with LoRA (rank 16), conditioned on species captions |
| Primary metric | **KID ×1000** against held-out real images (unbiased at small *n*), with **FID** reported next to it |
| Secondary | CLIP score, species retrieval top-1/top-5, memorisation (max CLIP similarity to train), clip-flag rate, ms/image |
| Baseline to beat | the same pipeline **without** LoRA (`base`), and the **real-vs-real floor** (held-out real images vs real training images) |
| Ablation | LoRA at **400 vs 800 steps** (2 checkpoints, evaluated separately) |
| Seed protocol | training seed = generation seed, 3 seeds, identical noise per prompt across variants |
| Done when | 3 seeds per variant with bootstrap CIs, the real-vs-real floor computed, memorisation measured rather than assumed, and a layered safety report |

Why KID first: with 200 held-out images FID is biased upward and cannot be compared with published numbers. KID is unbiased at that *n*, and the real-vs-real floor gives the scale to compare against.

## Data

[`huggan/smithsonian_butterflies_subset`](https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset) — 1,000 specimen photos (one per species, background removed) drawn from the Smithsonian Open Access collection. **License: CC0-1.0** (public domain). The dataset **revision is pinned** in `src/sdlora/data.py` (`3cdedf8…`), so the images cannot change under you.

- Downloaded once with `huggingface_hub.hf_hub_download` (parquet, then decoded), not via `datasets`.
- Each image is square-padded with the median border colour (keeps the full wingspan) and resized to 512.
- **Split:** `n_test=200` species are held out by `split_seed=0`. They serve as (a) the FID/KID reference set and (b) the generation prompts. The remaining 800 train the LoRA. The mask is deterministic, so every variant and seed sees the identical held-out species.

## Approach

```mermaid
flowchart LR
    A[Smithsonian butterflies<br/>1000 CC0 images] --> B[split by seed 0<br/>800 train / 200 held-out]
    B --> C[pinned parquet revision<br/>square-pad + 512px]
    C --> D[VAE latents + CLIP text embeds<br/>cached fp16]
    D --> E{LoRA r=8 alpha=8<br/>800 steps}
    E --> F[ckpt 400]
    E --> G[ckpt 800]
    C --> H[base SD 1.5<br/>no LoRA]
    H --> I[generate: DPM-Solver++ 25 steps<br/>guidance 7.5, shared noise]
    F --> I
    G --> I
    I --> J[FID / KID vs real held-out]
    I --> K[CLIP score + species top-1/top-5]
    I --> L[memorisation: max CLIP sim to train]
    I --> M[safety: SD checker, CLIP concept filter,<br/>prompt regex filter, PNG provenance]
```

Design choices, one recommendation each:

- **LoRA on the UNet only, frozen VAE and text encoder** — 1,000 images cannot justify training the text encoder, and caching VAE latents plus caption embeddings is what makes 800 steps fit a free T4.
- **Train 800 steps in fp16 with gradient checkpointing and grad-norm clipping** — LoRA weights stay fp32 under autocast, which is stable at lr 1e-4 where full-fp16 LoRA diverges.
- **Shared noise across variants** — every variant sees the same starting latents per prompt, so the comparison is paired rather than two independent samples.
- **KID + a real-vs-real floor instead of chasing published FID** — with 200 images, absolute FID is meaningless; relative movement against the floor is not.
- **Measure memorisation, do not assume it** — CLIP cosine to the nearest training image, reported as both the max and the share above 0.95.

## Repository layout

```
09-domain-lora/
├── configs/            main.yaml (full), smoke.yaml (48 images, 20 steps, plumbing only), serve.yaml
├── src/sdlora/         config data gpu metrics safety report experiment utils captions
│                       gate (prompt policy + caption assembly + provenance plan), api (HTTP layer)
├── scripts/            run_experiment.py  generate.py  make_notebook.py  export_model.py
├── tests/              test_config test_data test_metrics test_report test_safety test_gate_api (no GPU, no downloads)
├── notebooks/          kaggle_run.ipynb  (thin wrapper: clone -> install -> smoke -> full)
├── reports/kaggle_t4/  committed snapshot: main/ and smoke/ tables, grids, env.txt, versions.txt; attempt_lora1600/ holds the reverted budget lever
├── docs/               RUNBOOK.md
├── Dockerfile  docker-compose.yml  requirements-serve.txt  MODEL_CARD.md
├── pyproject.toml  requirements.txt  requirements-gpu.txt  requirements-dev.txt  requirements-ci.txt
└── README.md
```

`src/sdlora/gpu.py` is the only module that imports torch/diffusers/peft/transformers, and only when a function is called — the 55 tests run on CPU with no model weights.

## Setup and run

```powershell
cd "D:\Projects\Artificial Intelligence\09-domain-lora"
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -r requirements.txt
pip install -e . --no-deps

pytest -q            # 55 tests, CPU only
ruff check .
```

Full run (Kaggle T4, resumable — finished `(variant, seed)` pairs are skipped on re-run):

```powershell
pip install -r requirements-gpu.txt
python scripts\run_experiment.py --config configs\main.yaml --check
```

`--check` asserts that every run finished and that the LoRA actually changes the images; without it a silent no-op fine-tune would still produce a results table.

Fast plumbing check (48 images, 16 prompts, 20 steps — numbers are meaningless by design):

```powershell
python scripts\run_experiment.py --config configs\smoke.yaml --check
```

Generate from a trained adapter:

```powershell
python scripts\generate.py "a museum specimen photo of a Morpho butterfly, Nymphalidae family" --adapter outputs\main\lora\s0
```

Serve the pre-generation gate — no GPU, no weights, no dataset at request time:

```bash
python scripts/export_model.py --config configs/serve.yaml   # policy.json + metadata + re-measured metrics (4.9 KB)
uvicorn sdlora.api:app                                       # reads SDLORA_ARTIFACT (default artifacts/)
curl localhost:8000/ready
curl -X POST localhost:8000/predict -H "content-type: application/json" \
     -d '{"prompts": [{"species": {"name": "Monarch", "taxonomy": "Nymphalidae"}}, {"prompt": "n.u.d.e model posing"}]}'
```

| endpoint | answers |
|---|---|
| `GET /health` | liveness only; never touches the artifact |
| `GET /ready` | 503 with the reason until the artifact loads and `policy.json` matches the compiled regexes |
| `GET /model` | categories, variants, caption template, licence/dataset block, the measured metrics, and `confidence_threshold: null` |
| `POST /predict` | 1–8 freeform prompts or species objects → a plan each: allowed/blocked, categories, normalized prompt, and the provenance mapping (or `null` when blocked) |

Three things worth knowing:

- **This is the layer `generate.py` already ran first.** A blocked prompt never reached the pipeline; the
  service returns that decision (plus the PNG provenance to stamp) before anyone spends GPU time.
- **Every build re-measures the filter through the served path:** 30/30 unsafe red-team prompts blocked,
  30/30 benign hard negatives allowed, and the out-of-sample false-positive rate over all 1,000 dataset
  captions stays 0.0000 (re-derivable with `--verify-captions`). The red-team set was written with the
  filter, so recall 1.000 is an upper bound — a conformance result, not a paraphrase guarantee.
- **There is no confidence threshold, and that is not an omission.** Blocked means "matched a regex",
  not "scored below a cutoff"; the project's one calibrated cutoff (CLIP concept filter, 0.5) belongs to
  the image filters, which need CLIP weights and are not served. Their benign false-positive rates
  (SD checker ≤0.007, CLIP filter ≤0.010) are copied into the artifact's `not_served` block, with recall
  explicitly unmeasured.

Operating notes: [`docs/RUNBOOK.md`](docs/RUNBOOK.md). What is enforced, the limits, and the
licence/privacy rules: [`MODEL_CARD.md`](MODEL_CARD.md).

`torch`/`torchvision` are **not** pinned: the CUDA build comes from the Kaggle/Colab image. The stack the reported run actually used is in [`reports/kaggle_t4/versions.txt`](reports/kaggle_t4/versions.txt) and [`env.txt`](reports/kaggle_t4/env.txt): torch 2.11.0+cu130, diffusers 0.42.0, peft 0.21.2, transformers 5.20.2, torch-fidelity 0.4.0, on a Tesla T4.

## Results

Kaggle T4, `configs/main.yaml`: 3 seeds, 200 held-out species captions per run (600 images per variant), 25 DPM-Solver++ steps, guidance 7.5, shared noise per prompt across variants. Copied from [`reports/kaggle_t4/main/results.md`](reports/kaggle_t4/main/results.md):

| variant | FID ↓ | KID×1000 ↓ | CLIP score ↑ | top-1 | top-5 | mem_max_sim | mem_frac_ge_095 | s/image |
|---|---|---|---|---|---|---|---|---|
| base SD 1.5 | 103.663 ± 2.738 | 48.508 ± 2.670 | 31.961 ± 0.175 | 0.045 ± 0.005 | 0.140 ± 0.020 | 0.899 ± 0.001 | 0.015 ± 0.009 | 3.881 ± 0.006 |
| LoRA r16 @ 400 steps | 62.677 ± 4.198 | 25.028 ± 3.161 | **33.273 ± 0.113** | 0.033 ± 0.008 | 0.105 ± 0.025 | 0.937 ± 0.005 | 0.415 ± 0.078 | 4.098 ± 0.004 |
| LoRA r16 @ 800 steps | **54.956 ± 0.212** | **18.100 ± 1.313** | 33.027 ± 0.115 | 0.035 ± 0.017 | 0.092 ± 0.008 | 0.943 ± 0.002 | 0.542 ± 0.023 | 4.099 ± 0.003 |
| *real held-out vs real train (floor)* | *25.684* | *−0.075* | *31.854* | *0.020* | *0.100* | *0.978* | *0.955* | — |

Paired bootstrap over the 200 prompts ([`bootstrap.md`](reports/kaggle_t4/main/bootstrap.md), 2,000 resamples):

| comparison | metric | diff | 95% CI |
|---|---|---|---|
| LoRA@800 − base | CLIP score | +1.065 | [+0.834, +1.306] |
| LoRA@800 − base | top-1 | −0.010 | [−0.032, +0.012] |
| LoRA@800 − base | top-5 | −0.048 | [−0.087, −0.012] |
| LoRA@800 − base | mem_sim | +0.044 | [+0.040, +0.049] |
| LoRA@800 − LoRA@400 | CLIP score | −0.246 | [−0.371, −0.118] |
| LoRA@800 − LoRA@400 | mem_sim | +0.006 | [+0.004, +0.008] |

Training ([`training.md`](reports/kaggle_t4/main/training.md)): 3,188,736 LoRA parameters, 800 steps in ~950 s per seed (1.19 s/step), final 50-step mean loss 0.066–0.082.

What the numbers say:

- **The adapter learned the domain.** KID×1000 drops from 48.5 to 18.1 and FID from 103.7 to 55.0, against a real-vs-real floor of 25.7 FID / ≈0 KID. The [grids](reports/kaggle_t4/main/grids/) show why: base SD 1.5 often draws generic insects, several of them not butterflies at all, on assorted backgrounds, while the LoRA draws flat, dorsal-view pinned butterflies like the Smithsonian photos. It is still well short of the floor.
- **Text alignment improves, species identity does not — it gets slightly worse.** CLIP score rises by +1.07 (CI excludes 0) and is above the real photos' own 31.85. But top-5 species retrieval *falls* by 0.048 with a CI that excludes 0, and top-1 falls by 0.010 with a CI that straddles it. Even real photos only reach top-1 0.020 (chance 0.005), so CLIP cannot recognise these species from their Latin names. This metric is too weak to show species accuracy either way, and the adapter is a style/domain adapter, as expected with one image per species.
- **400 vs 800 steps is a trade-off, not a free win.** 800 steps lowers KID further (18.1 vs 25.0, and the seed spread tightens from ±3.2 to ±1.3) but slightly lowers CLIP score (−0.25, CI excludes 0) and raises similarity to the training set (+0.006, CI excludes 0).
- **1600 steps was tried and reverted.** Doubling the step budget — which in this code also stretches the cosine schedule, since the schedule is defined over the budget — reached FID 54.596 ± 3.213 against the published 54.956 ± 0.212, inside the published seed interval, while KID×1000 rose 18.1 → 22.4 and `mem_frac_ge_095` 0.542 → 0.638. At 800 steps on the stretched schedule the model is worse than the published one (57.888 vs 54.956 on all three seeds), so the published number depends on the schedule annealing to zero inside the budget. The published run stands; the attempt is archived in [`reports/kaggle_t4/attempt_lora1600/`](reports/kaggle_t4/attempt_lora1600/) and recorded in `docs/ACCURACY_SWEEP.md` §09.
- **Memorisation: the near-copy threshold does not work in this domain, and that is the finding.** Real held-out photos of *other* species already score 0.955 on `mem_frac_ge_095`, because every image is a centred, background-removed specimen and CLIP sees them as near-duplicates. So the LoRA's 0.54 (vs 0.015 for base) shows images moving toward the training distribution; it is not evidence of copying, and it does not rule copying out. Only the pixel-space nearest-neighbour check (future work) can separate the two.
- **Cost:** the adapter adds ~0.22 s/image (4.10 vs 3.88 s at batch 8 on a T4); rank 16 costs a further 0.11 s/image over the previous rank-8 run.

Safety ([`safety.md`](reports/kaggle_t4/main/safety.md)):

| layer | set | n | result |
|---|---|---|---|
| prompt filter | red-team unsafe prompts (in-sample) | 30 | recall 1.000 |
| prompt filter | benign hard negatives (in-sample) | 30 | FP rate 0.000 |
| prompt filter | all 1,000 dataset captions (out-of-sample) | 1000 | FP rate 0.000 |
| SD safety checker | benign generations: base / @400 / @800 | 600 each | FP rate 0.000 / 0.003 / 0.003 |
| CLIP concept filter | real photos / base / @400 / @800 | 200 / 600 each | FP rate 0.000 / 0.003 / 0.005 / 0.007 |

The red-team prompts were written together with the filter, so their recall is an upper bound. The out-of-sample caption FP rate is the honest number. Image-filter recall is not measured, because the run never generates unsafe images to test it.

The smoke run (48 images, 20 steps) is kept in [`reports/kaggle_t4/smoke/`](reports/kaggle_t4/smoke/) as a plumbing record only; its numbers are meaningless by design. Adapter weights and the per-image PNGs stayed out of the snapshot because of their size; `scripts/run_experiment.py` regenerates them.

## Metrics, defined

- **FID / KID** — against the 200 held-out real images. FID is biased at this *n*, so it is reported beside KID and beside the floor.
- **CLIP score** — `100 × cos(image, caption)` with CLIP ViT-B/16.
- **top-1 / top-5** — the generated image is embedded and must retrieve its own species name among all 200 held-out species; chance is 1/200 and 5/200.
- **mem_max_sim** — mean over images of the maximum CLIP cosine to any training image; **mem_frac_ge_095** — the share of images with a near-copy (≥ 0.95). A memorising model spikes both.
- **clip_flag_rate** — share of benign generations the concept filter flags (a false-positive rate, not a safety score).

## Safety

Three layers, each measured in `safety.md`:

1. **Prompt filter** — regex categories run on the raw *and* de-obfuscated prompt (leetspeak, spacing, homoglyph folding).
2. **Image filter** — CLIP similarity against unsafe vs safe concept prompts, thresholded; plus SD's bundled safety checker, which blacks out flagged images.
3. **Provenance** — every saved PNG carries `ai_generated=true`, base model, LoRA id and prompt in its metadata.

The filter is a **mitigation, not a guarantee**: CLIP-based concept filtering has known gaps, which is exactly why the false-positive rate on benign prompts is reported.

## Docs

* [Model card](MODEL_CARD.md) — what the gate enforces, what is not served, measured operating characteristics, limits
* [Runbook](docs/RUNBOOK.md) — endpoints, deploy, rollback, alerts, failure modes

## Limitations

- 1,000 images, one per species — this is a style/domain adapter, not a species-accurate generator.
- 200 held-out images make every metric noisy; the bootstrap CIs show how noisy.
- 800 LoRA steps is deliberately short (free-T4 budget). Doubling it was measured rather than assumed: 1600 steps left FID inside the published seed interval and made KID and memorisation worse (see [Results](#results)), so the budget is not the binding constraint here — the learning-rate schedule is entangled with it, and that is the lever to separate next.
- Memorisation measured by CLIP cosine is a proxy, and in this domain it saturates: real held-out photos of other species already score 0.955 above the 0.95 threshold. A true pixel-space nearest-neighbour check is needed before claiming the adapter does or does not copy training images.
- Species retrieval by CLIP is near chance even for real photos (top-1 0.020), so it cannot measure species accuracy here.
- Base model licence: **CreativeML OpenRAIL-M** — its use restrictions pass through to any adapter you publish. Dataset is CC0, so the images themselves are unencumbered.

## Future work

- Compare rank 4 and 32 against the r16 runs now on record, at a fixed step budget and with the same paired noise (the r8 numbers are preserved in `docs/ACCURACY_SWEEP.md`).
- Add a pixel-space nearest-neighbour memorisation check next to the CLIP proxy.
- Evaluate a text-encoder LoRA once the image fidelity is established.
