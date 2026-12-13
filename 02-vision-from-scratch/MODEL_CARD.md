# Model card — vision-from-scratch (P02)

Last updated 2026-12-13. Covers the image-classification service in `dlfund.api`.

## Model details

| | |
|---|---|
| Task | 10-way image classification (CIFAR-10, or MNIST with the MNIST bundle) |
| Architectures | `linear` (softmax regression), `mlp`, `cnn` (1.1 M params, written by hand), `resnet18` (ImageNet-pretrained, 11.2 M params) |
| Served artifact | one bundle written by `scripts/export_model.py` — weights + the config needed to rebuild the architecture + provenance. No weights are committed |
| Preprocessing | the training-time transform with augmentation off: RGB (or grayscale for MNIST), bilinear resize to the model's native size, dataset mean/std normalisation. `resnet18` is resized to 224 px and ImageNet-normalised, matching its pretraining |
| Output | top-k `{label, probability}` from a softmax over the 10 classes |
| Licence | code MIT; CIFAR-10 and MNIST are permissively licensed research datasets; no model weights are redistributed |

The service is architecture-agnostic: `--model` at export time decides what is served, and
`/model` reports it. There is no default weight file, because there is no default checkpoint
in the repository.

## Intended use

* Demonstrating a hand-written training loop, from-scratch models and a calibrated
  comparison against a pretrained baseline, with the same weights reachable over HTTP.
* Teaching/demo use: showing that a 1.1 M-parameter CNN written by hand reaches 0.907 on
  CIFAR-10 while a linear model gets 0.327.
* Regression testing of the preprocessing path — the tests assert the served transform
  matches training (augmentation off).

## Out of scope — do not use it for

* Any real visual decision: safety, moderation, medical imaging, identity, surveillance.
  CIFAR-10 images are 32×32 thumbnails of ten object classes; a photo from a phone is out of
  distribution and the model will still return a confident-looking top-3.
* Fine-grained or open-set recognition. The label set is closed; unknown objects are forced
  into one of ten classes.
* Adversarial or malicious input: no input sanitisation beyond size limits, and no defence
  against adversarial examples.

## Training data

* **CIFAR-10** (60,000 32×32 colour images, 10 classes) and **MNIST** (70,000 28×28 grayscale
  digits), loaded through `torchvision.datasets`. The official train split is carved into
  45,000 train / 5,000 validation with a fixed `split_seed=42`; the official test split is
  scored once per model.
* Training augmentations (train only): random crop with 4-px padding and horizontal flip for
  CIFAR-10; small random affine for MNIST. Serving applies neither.
* Class balance is even in both datasets.

## Metrics

From `reports/kaggle_t4/results.md` (one Kaggle T4, 3 seeds, mean ± std on the test split):

| dataset | model | test accuracy | macro-F1 | params |
|---|---|---|---|---|
| CIFAR-10 | linear (baseline) | 0.3266 ± 0.0042 | 0.3101 ± 0.0062 | 0.03 M |
| CIFAR-10 | mlp | 0.5752 ± 0.0034 | 0.5697 ± 0.0030 | 1.7 M |
| CIFAR-10 | **cnn (from scratch)** | **0.9068 ± 0.0013** | 0.9066 ± 0.0012 | 1.1 M |
| CIFAR-10 | resnet18 (pretrained, 224 px) | **0.9613 ± 0.0017** | 0.9613 ± 0.0017 | 11.2 M |
| MNIST | cnn | 0.9963 ± 0.0004 | 0.9962 ± 0.0004 | 1.1 M |
| MNIST | linear (baseline) | 0.8502 ± 0.0041 | 0.8477 ± 0.0046 | 0.01 M |

The served model is **one checkpoint, one seed**, not the 3-seed mean above. Its own accuracy
is whatever the training run recorded; `/model` returns the metrics copied from that run, and
`scripts/export_model.py` refuses to invent them.

Ablations (one change each from the full recipe) are worth reading before trusting a single
number: removing augmentation costs **6.2 points** (0.8447) and removing OneCycle costs 6.7
points (0.8394), both far larger than the ±0.001 seed spread. Mixed precision was a tie
(+0.1) on accuracy while halving training time.

## Limitations

* Random-weight bundles are legitimate artifacts of this repo (the tests build one), and they
  classify nothing useful. Always check `/model` for `metrics` before trusting outputs.
* No out-of-distribution detection: every input gets a top-k.
* CIFAR-10 is 32×32; the service resizes anything larger, which throws away detail and changes
  the distribution.
* Pretrained ResNet-18 numbers depend on torchvision's ImageNet weights; a different torchvision
  release can move them slightly.
* No batching across requests and no GPU path in the service; a single CPU forward pass is the
  whole design.

## Ethical considerations

Image classifiers invite misuse well beyond their accuracy: surveillance, moderation at scale,
or gating access. This one is trained on 60,000 research thumbnails with ten labels, has no
person/identity category, and is not evaluated on any demographic slice. Do not deploy it on
people. No user images are stored; requests are logged as counts and predicted labels only.

## Maintenance

* Export: `python scripts/export_model.py --checkpoint <best.pt> --model cnn --dataset cifar10
  --metrics <run metrics.json>`.
* Retrain: `python scripts/run_experiment.py --config configs/cifar10.yaml` (GPU, ~7 min per
  model per seed on a T4).
* The bundle records the checkpoint's SHA-256 and the torch/torchvision versions; a mismatch
  between the training and serving environment is visible in `/model`.
