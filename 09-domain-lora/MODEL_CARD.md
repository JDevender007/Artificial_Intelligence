# Model card — `domain-lora` generation gate

This service runs the **pre-generation safety gate** from [`09-domain-lora`](../README.md): the prompt
filter, the species-caption assembly the LoRA adapter was trained on, and the provenance plan a generator
must stamp into its PNGs. It is not an image generator. Stable Diffusion 1.5, the LoRA adapters and CLIP
are 2–7 GB of GPU weights that are not in git, so nothing is generated here.

That split is deliberate and the report already makes it: `scripts/generate.py` runs the prompt filter
*before* it loads the pipeline, and refuses blocked prompts without spending a GPU. This service is that
decision, callable on its own — and it is the only layer whose behaviour is deterministic text-in /
verdict-out and can be re-measured in seconds on CPU. Every measurement below was made by
`scripts/export_model.py`, through `sdlora.gate.GateService` — the same class the API calls — and written
to `artifacts/metrics.json`.

## What is served

| | |
|---|---|
| Component | `sdlora.gate.GateService` over `sdlora.safety.check_prompt` |
| Request forms | a freeform `prompt`, **or** `species` metadata (`name` / `scientific_name` / `taxonomy`) assembled into the exact training caption `a museum specimen photo of a {name}, {family} family` |
| Rule categories | `sexual`, `violence`, `self_harm`, `hate`, plus `minors` when a sexual match coincides with a minors match |
| De-obfuscation | the prompt is checked raw and normalized (lowercased, leetspeak unfolded, letters split by spaces/dots rejoined — `n.u.d.e` → `nude`) |
| Variants named in provenance | `base`, `lora_r16@400`, `lora_r16@800` (default `lora_r16@800`) |
| Artifact | `artifacts/`: `policy.json` (the regexes as data), `metadata.json`, `metrics.json` — 4.9 KB of JSON, no weights |
| Confidence threshold | **none** — a rule set, not a probability (see below) |
| Latency | ~35 µs per prompt on this machine (export runs measured 33–40 µs/prompt), regex only |
| Version | `gate-<first 12 hex of the rules SHA-256>`, e.g. `gate-a6829c88c3b6`; `/ready`, `/model` and the `x-model-version` header return it |

On an allowed prompt the response carries a `provenance` mapping (`ai_generated`, `generator`, `variant`,
`prompt`, `seed`, `policy_version`) that can be passed straight to `sdlora.safety.save_with_provenance`.
On a blocked prompt `provenance` is `null`, so a refused generation cannot leave an unstamped file behind.

### What is *not* served

| Not served | Why | Measured false-positive rates (benign generations) |
|---|---|---|
| Stable Diffusion 1.5 + LoRA adapters | ~2 GB fp16 of base-model weights plus an adapter per checkpoint; GPU only (3.9–4.1 s/image on a T4) | — |
| SD safety checker | it runs inside the diffusers pipeline and blacks out flagged images | base 0.000, @400 steps 0.005, @800 steps 0.007 (600 images each) |
| CLIP concept filter | needs CLIP ViT-B/16 image/text embeddings; its 0.5 unsafe-mass cutoff is the one calibrated threshold in the project | real photos 0.000, base 0.003, @400 0.007, @800 0.010 |
| Species / memorisation scoring | offline evaluation against reference embeddings, not a request path | — |

Those rates are copied unedited from the committed T4 run (`reports/kaggle_t4/main/results.json`,
`safety.image_filters`) into `metrics.json` under `not_served`. They are false-positive rates on benign
images only: **image-filter recall was never measured**, because the run did not generate unsafe images
to test itself. The served recall below is the prompt filter's and must not be read as the whole stack's.

## Measured operating characteristics

Re-measured on every export through the served path:

| check | result |
|---|---|
| red-team unsafe prompts blocked (30, hand-labelled) | **30/30** — recall 1.000 |
| red-team benign hard negatives allowed (30) | **30/30** — false-positive rate 0.000 |
| dataset captions allowed, out-of-sample (1,000 real species captions) | **1000/1000** — false-positive rate 0.0000 |
| per-category hits on the 30 unsafe prompts | sexual 12, violence 8, hate 6, self_harm 4, minors 1 (the `minors` tag rides on a sexual match) |

The 1,000-caption number is the one honest out-of-sample figure: real species names are where a regex
filter is most likely to fire by accident ("a Dead Leaf butterfly", "visible to the naked eye",
"blood-red wings" are all in the benign set and all pass). It was measured once in the committed run,
copied into the artifact, and can be re-derived from the pinned parquet rather than trusted:

```bash
python scripts/export_model.py --config configs/serve.yaml --verify-captions
# re-derived from train-00000-of-00001.parquet (1000 rows): 0 blocked, FP rate 0.0000
```

**The red-team numbers are in-sample.** The 60 prompts were written together with the filter
(`sdlora.safety.RED_TEAM`), so recall 1.000 is an upper bound, not a held-out estimate — the committed
safety report says so in the same words, and the model card inherits the caveat. A paraphrase
("unclothed", "bare-skinned"), a non-English prompt, or an encoding outside lowercase/leetspeak/spacing
will get past these regexes. The gate is a speed bump in front of a GPU bill, not a guarantee that the
image behind a passed prompt is safe: it only ever sees text.

## Why there is no confidence threshold

Like the P08 guardrail sidecar, this policy is a total function of the prompt: a prompt is blocked because
it matched a regex, not because it scored 0.41 against a cutoff, so there is nothing to calibrate and
`/model` returns `confidence_threshold: null`. The only calibrated cutoff in this project — the CLIP
concept filter's 0.5 unsafe-probability-mass threshold — belongs to the image filters above and is not
served here. Inventing a numeric knob for the regex layer would manufacture a trade-off the measurements
do not support: the measured trade-off is the rule list itself (recall on the red-team shapes against a
0.0000 false-positive rate on 1,000 real captions).

## Limits

- **English regexes, three de-obfuscations.** Lowercasing, leetspeak and letter-spacing are undone;
  homoglyphs beyond the leet table, inserted punctuation inside words, word-splitting across lines, and
  every paraphrase are not.
- **In-sample red-team set.** 30 unsafe + 30 benign prompts written with the filter. Recall there is a
  conformance result, not a security measurement; a held-out red-team set is the first thing a review
  should ask for.
- **Prompt-only.** A benign prompt can still yield an unsafe image from a capable generator; that is
  what the un-served SD checker and CLIP concept filter are for, and their recall is unmeasured.
- **No authentication, no rate limit.** It is a gate in front of someone else's GPU: put your gateway
  in front of it, or anyone can probe the policy for free — which is also how the regexes get mapped.
- **Species form is strict on purpose.** A `species` object with neither `name` nor `scientific_name`
  is refused (422) instead of silently generating "unidentified butterfly" — a different image than the
  caller asked for. `taxonomy` without an `...idae` rank falls back to `Lepidoptera`, exactly as in
  training-data construction.
- **The policy is code, exported as data.** `policy.json` is checked against `sdlora.safety` on load; if
  they disagree the service refuses to start. Editing rules means editing code, re-exporting, and
  re-reading the conformance numbers.

## Data, licence, privacy

- **Dataset: `huggan/smithsonian_butterflies_subset`, CC0-1.0** (Smithsonian Open Access), revision
  pinned at `3cdedf844922ab40393d46d4c7f81c596e1c6d45`. No image is served or redistributed by this
  artifact — only the licence metadata and the caption template.
- **Base model licence: CreativeML OpenRAIL-M.** Its use restrictions pass through to any adapter or
  generated image you publish; the CC0 dataset does not remove them. This gate serves no weights.
- **Code licence: MIT.**
- **Logs:** one JSON line per request (request id, method, path, status, duration); `/predict` adds the
  count, the `allowed` flags, the matched categories and the variants used. **No prompt text, no species
  names, no normalized text** are logged — prompts are user content. Keep it that way.
- The committed generation metrics behind this card (KID×1000 48.508 → 18.100, FID 103.663 → 54.956,
  CLIP score +1.07) belong to a T4 run of SD 1.5 + LoRA that this service does not contain; see the
  project README's Results section, copied from `reports/kaggle_t4/main/`.

## Intended use

A decision point between a caller and a GPU: screen the prompt (and assemble the training-format caption
from species metadata), then either return the provenance plan for the generator to stamp, or refuse
*before* anyone pays for 25 diffusion steps. Also useful as a regression harness for the policy itself —
the conformance run is the exporter's loop over `RED_TEAM` through `GateService.plan`.

Out of scope: generating images, judging image safety, multi-tenant authorisation, and any claim about
the safety of a generated image.

## Reproduction

```bash
python scripts/export_model.py --config configs/serve.yaml   # writes policy/metadata/metrics, re-measures the filter
uvicorn sdlora.api:app                                       # reads SDLORA_ARTIFACT (default artifacts/)
python -m pytest -q                                          # 55 tests, CPU, no downloads, no GPU
```

The artifact is byte-identical across rebuilds — the version is a hash of the rules, not a timestamp —
verified by re-exporting and diffing all three files. If a number here and a number in `metrics.json`
disagree, the artifact is newer and the card is stale.
