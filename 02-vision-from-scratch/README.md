# CIFAR-10/MNIST: MLP and CNN from scratch vs a pretrained ResNet-18

![CI](https://github.com/JDevender007/Artificial_Intelligence/actions/workflows/p2-ci.yml/badge.svg)

The goal is to show the training machinery that frameworks hide. Fully connected layers are written by hand (`x @ W.T + b`, He init), and the training loop is written by hand too: no `Trainer` or Lightning. Around them: augmentation, a per-batch LR schedule, mixed precision, early stopping, checkpoint/resume and TensorBoard. Everything runs on MNIST, then CIFAR-10, and is compared against a pretrained ResNet-18 fine-tune.

## Problem and success criteria

| | |
|---|---|
| Task | 10-class image classification |
| Metrics | test **accuracy** (primary), macro-F1, test cross-entropy, loss/accuracy curves, confusion matrix |
| Efficiency | parameters (M), training images/s, wall-clock minutes |
| Baseline | softmax regression (`linear`): one hand-written linear layer on raw pixels |
| Protocol | mean ± std over 3 seeds; one fixed train/val split; the official test set is used once, for the best-val-loss weights |

## Data

| | MNIST | CIFAR-10 |
|---|---|---|
| Source | `torchvision.datasets.MNIST` | `torchvision.datasets.CIFAR10` |
| Size | 60k train / 10k test, 28×28 grey | 50k train / 10k test, 32×32 RGB |
| Split | 55k train / 5k val (split_seed 42), official test | 45k train / 5k val (split_seed 42), official test |
| Licence | Commonly redistributed under CC BY-SA 3.0 (Y. LeCun & C. Cortes) | No formal licence; published by A. Krizhevsky for research use. Cite Krizhevsky (2009) |

The ResNet-18 weights (`ResNet18_Weights.IMAGENET1K_V1`, BSD-3 code) were trained on ImageNet, whose images have their own non-commercial terms. That is fine for this educational project, but check before any commercial use. Neither dataset contains personal data. CIFAR-10 images are tiny internet photos scraped in 2008.

`python scripts/download_data.py` prints n, shape and per-class min/max for every split, so the numbers above can be checked.

## Approach

```mermaid
flowchart LR
    A[torchvision dataset] --> B[fixed train/val split<br/>split_seed=42]
    B --> C[train transforms<br/>crop+flip / affine]
    B --> D[eval transforms]
    C --> E[DataLoader<br/>seeded generator + workers]
    E --> F{model}
    F -->|baseline| G[softmax regression<br/>ScratchLinear]
    F --> H[MLP<br/>ScratchLinear+BN+ReLU+dropout]
    F --> I[SmallCNN<br/>64-128-256, GAP]
    F --> J[ResNet-18 ImageNet<br/>new head, fine-tune all]
    G & H & I & J --> K[hand-written loop<br/>AMP autocast + GradScaler<br/>OneCycle per batch, early stop]
    K -->|every epoch| L[last.pt resume<br/>best.pt on val loss]
    K --> M[TensorBoard]
    L --> N[test once with best.pt]
    N --> O[results.md mean ± std<br/>confusion, per-class, curves]
```

| Model | What it shows | Params (CIFAR-10) |
|---|---|---|
| `linear` (baseline) | how far raw pixels get you | 0.03M |
| `mlp` (512-256) | depth without spatial structure; BN and dropout | ~1.7M |
| `cnn` (VGG-style, 3 stages + global average pool) | convolution's inductive bias at a similar parameter count | ~1.15M |
| `resnet18` (pretrained) | transfer learning. Input is upsampled to 128 px with ImageNet normalisation | ~11.2M |

Trade-offs, one recommendation each:

- **SGD + Nesterov with OneCycle**, not Adam. It reaches better test accuracy on small CNNs in a fixed epoch budget, and the schedule is stepped per batch.
- **Early stopping on val loss**, not val accuracy. Loss is smoother and catches over-confidence earlier.
- **No weight decay on biases or BN parameters.** Decaying them hurts BN's scale and gives no regularisation benefit.
- **fp16 autocast + GradScaler** (`torch.amp`; `torch.cuda.amp` is deprecated since torch 2.4). It roughly doubles throughput on an RTX 3050 with no accuracy loss. The `no_amp` ablation measures this.
- **ResNet-18 at 128 px, not 224.** It fits in 4 GB of VRAM with batch 128 and is about 3× faster; most of the transfer benefit is kept.

Recent API changes this code follows: `weights=` replaces the removed `pretrained=` in torchvision; `torch.amp.GradScaler("cuda")` replaces `torch.cuda.amp.GradScaler`; `torch.load(..., weights_only=True)` is the default since torch 2.6. `best.pt` (weights only) loads that way; `last.pt` also holds optimiser and RNG state, so it is loaded with `weights_only=False`. Only ever load a `last.pt` you created yourself.

## Repository structure

```
02-vision-from-scratch/
├── configs/            cifar10.yaml, mnist.yaml, smoke.yaml, ablations.md
├── src/dlfund/
│   ├── config.py       dataclass configs + --set overrides + validation
│   ├── data.py         datasets, transforms, fixed split, seeded loaders
│   ├── models.py       ScratchLinear, MLP, SmallCNN, ResNet-18 head swap
│   ├── train.py        training loop, AMP, schedules, early stopping, checkpoints
│   ├── evaluate.py     metrics, per-class, confusions, mean ± std tables
│   ├── plots.py        learning curves, confusion matrices
│   ├── experiment.py   seeds × models runner (resumable)
│   └── utils.py        seeding, device, logging
├── scripts/            run_experiment.py, download_data.py, compare_ablations.py
├── tests/              35 tests on CPU with FakeData (no download)
├── notebooks/          kaggle_run.ipynb (thin wrapper)
├── reports/            committed snapshot of the final runs
└── docs/               INTERVIEW.md, DEMO_SCRIPT.md, CAREER.md
```

## Setup and usage

```bash
python -m venv .venv && .venv\Scripts\activate          # or source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-dev.txt && pip install -e . --no-deps
python scripts/download_data.py                                     # MNIST 11 MB, CIFAR-10 170 MB
python scripts/run_experiment.py --config configs/smoke.yaml        # 2-minute sanity check, not reportable
python scripts/run_experiment.py --config configs/mnist.yaml        # 3 seeds × 3 models
python scripts/run_experiment.py --config configs/cifar10.yaml      # 3 seeds × 4 models
tensorboard --logdir outputs/cifar10/tb
pytest && ruff check .
```

Local notes (Windows laptop, RTX 3050 4 GB):

- **Reuse an existing CUDA torch** instead of downloading 2.5 GB again: `uv venv --python 3.13 --system-site-packages .venv`, then `uv pip install --python .venv/Scripts/python.exe -e . --no-deps`.
- **Offline MNIST:** if a Keras copy exists at `~/.keras/datasets/mnist.npz`, `python scripts/mnist_from_npz.py` writes torchvision's raw idx files to `data/MNIST/raw`. The per-class counts match the official set.
- **DataLoader workers on Windows** are spawned processes, and each one reloads torch's CUDA DLLs, which commits several hundred MB per worker. When other jobs already hold most of the commit limit, workers die with `WinError 1455 (paging file too small)`. Use `--set data.num_workers=0`. On Windows, val/test loaders always run in-process.
- CIFAR-10 (170 MB) and the ImageNet ResNet-18 weights were too slow to download on this connection, so the CIFAR-10 runs go to Kaggle (`notebooks/kaggle_run.ipynb`).

Any config value can be overridden: `--set train.epochs=5 "models=[cnn]"`. Runs are **resumable**: finished (seed, model) pairs are skipped, and an interrupted model continues from `checkpoints/<run>/last.pt` (model, optimiser, scheduler, scaler, early-stopping and RNG state). On Kaggle, `notebooks/kaggle_run.ipynb` (GPU T4, Internet on, *Save & Run All*) runs MNIST, CIFAR-10 and the three ablations, then zips metrics, per-class tables and figures into `p2_results.zip`. Unzip it into `outputs/`, then copy into `reports/`.

Every step in the notebook is wrapped in a `sh()` helper that tees stdout and stderr to `/kaggle/working/logs/<step>.log` and aborts on the first non-zero exit. Kaggle marks a notebook **COMPLETE** even when a cell errors, and a bare `!python` line that fails leaves nothing behind — the logs remove that ambiguity.

The final cell **deletes** `data/` and every `checkpoints/` directory before zipping, rather than leaving them for Kaggle to capture. They are hundreds of megabytes of scratch and they crowd out the result files: the first sweep run returned an output tree containing `data/` and only the last-written `outputs/abl_*`, with `outputs/mnist` and `outputs/cifar10` missing from the download even though the run had produced them.

Reproducibility: `set_seed` seeds Python, NumPy and torch, and DataLoader workers are seeded through a generator. GPU runs use `cudnn.benchmark=True` for speed, so repeat runs agree to within about 0.1–0.3 accuracy points, not bit-for-bit. Set `deterministic=true` for bit-exact runs (slower). The test `test_same_seed_same_result` checks exact reproducibility on CPU.

## Serving

A trained checkpoint can be served over HTTP (`dlfund.api`). Training stays on the GPU; the
export step is CPU-only and packages weights + config + provenance into one bundle:

```bash
pip install -r requirements-serve.txt
python scripts/export_model.py \
    --checkpoint outputs/cifar10/checkpoints/<run>/best.pt \
    --model cnn --dataset cifar10 --metrics outputs/cifar10/<run>.json
uvicorn dlfund.api:app --port 8000
```

| endpoint | answers |
|---|---|
| `GET /health` | 200 while the process is alive — never touches the model, so a missing checkpoint cannot cause a restart loop |
| `GET /ready` | 200 with the model version once the bundle loads, 503 with the reason otherwise |
| `GET /model` | architecture, dataset, classes, input size, checkpoint SHA-256 and the training run's metrics |
| `POST /predict` | `{"images": ["<base64 PNG/JPEG>"], "top_k": 3}` → ranked labels, max 8 images per call |

Decisions worth knowing about:

- **The bundle, not the checkpoint, is the artifact.** `best.pt` is a bare `state_dict`
  (all a resume needs); rebuilding it requires the architecture and input size, so exporting
  writes them next to the weights. Pointing the service at a raw `best.pt` fails loudly.
- **Preprocessing is imported from training.** `ImageClassifier` calls the same
  `build_transforms(..., train=False)` the evaluation loader uses, so there is no second,
  drifting copy of the normalisation.
- **No weights are committed** (`artifacts/` is gitignored). `scripts/export_model.py` copies
  the metrics JSON from the run that produced the checkpoint and never invents a number; the
  tests build a random-weight bundle because the HTTP contract, not the accuracy, is what CI
  can check without 170 MB of CIFAR-10.
- The image is CPU-only (`libgomp` not needed here; torch CPU wheels), and `docker compose up
  --build` runs it against a mounted `./artifacts`.

Operating notes (deploy, rollback, alerts, failure modes) are in
[`docs/RUNBOOK.md`](docs/RUNBOOK.md); intended use and the out-of-scope list are in
[`MODEL_CARD.md`](MODEL_CARD.md).

## Results

Real runs on a Kaggle T4, test set, mean ± std over seeds 0, 1, 2. The committed snapshot is [`reports/kaggle_t4/results.md`](reports/kaggle_t4/results.md) and the raw kernel logs sit next to it in [`reports/kaggle_t4/`](reports/kaggle_t4/). Nothing is typed in by hand.

| dataset | model | test acc | macro-F1 | test loss | params (M) | train min | img/s |
|---|---|---|---|---|---|---|---|
| MNIST | linear (baseline) | 0.8502 ± 0.0041 | 0.8477 ± 0.0046 | 0.5601 ± 0.0049 | 0.01 | 1.7 | 7,704 |
| MNIST | mlp | 0.9883 ± 0.0003 | 0.9882 ± 0.0003 | 0.0367 ± 0.0011 | 0.5 | 1.9 | 7,395 |
| MNIST | cnn | **0.9963 ± 0.0004** | 0.9962 ± 0.0004 | 0.0107 ± 0.0010 | 1.1 | 2.1 | 6,813 |
| CIFAR-10 | linear (baseline) | 0.3266 ± 0.0042 | 0.3101 ± 0.0062 | 1.9625 ± 0.0095 | 0.03 | 0.7 | 6,112 |
| CIFAR-10 | mlp | 0.5752 ± 0.0034 | 0.5697 ± 0.0030 | 1.1887 ± 0.0035 | 1.7 | 3.8 | 5,871 |
| CIFAR-10 | cnn | 0.9068 ± 0.0013 | 0.9066 ± 0.0012 | 0.3321 ± 0.0006 | 1.1 | 4.1 | 5,547 |
| CIFAR-10 | resnet18 (ImageNet-pretrained, 224 px) | **0.9613 ± 0.0017** | 0.9613 ± 0.0017 | 0.1237 ± 0.0046 | 11.2 | 6.7 | 898 |

The ResNet now sees 224 px, the resolution its ImageNet weights were trained at, with batch 64 to
fit a 16 GB T4; the from-scratch CNN uses label smoothing 0.1. Both are in `configs/cifar10.yaml`.
At 128 px the ResNet scored 0.9535 ± 0.0011 on the same test set, so the resolution change was worth
+0.008 — the only accuracy lever in this project that survived its own test.

Ablations (from-scratch CNN, CIFAR-10, 3 seeds; one change each vs the full recipe):

| variant | test acc | Δ vs full | train min | img/s |
|---|---|---|---|---|
| full recipe (aug + OneCycle + AMP) | 0.9068 ± 0.0013 | – | 4.1 | 5,547 |
| no mixed precision (fp32) | 0.9080 ± 0.0032 | +0.1 (tie) | 9.0 | 2,484 |
| no augmentation | 0.8447 ± 0.0380 | −6.2 | 2.5 | 7,270 |
| no OneCycle (constant LR) | 0.8394 ± 0.0199 | −6.7 | 3.6 | 5,266 |

What the numbers say:

- **Convolution is the big step.** On CIFAR-10 the CNN (1.1M params) beats the MLP (1.7M params) by 33 points with fewer parameters, so the inductive bias matters, not the size. On MNIST the gap is only 0.8 points.
- **Pretraining adds 5.5 points** (0.9613 vs 0.9068), but it is the slowest row: 6.7 minutes against 4.1 at 898 vs 5,547 img/s. This mixes pretraining with ~10× capacity and 224 px inputs; see Limitations.
- **Mixed precision roughly doubles throughput** (5,547 vs 2,484 img/s, 2.2×) at equal accuracy: the +0.1 for fp32 is well inside 1 std of the fp32 runs.
- **Augmentation and the LR schedule each matter a lot:** −6.2 and −6.7 points. Without them the runs also have 15–29× higher seed std (0.020–0.038 vs 0.0013) and stop early: no-aug ran 24.0 ± 7.9 of 30 epochs before early stopping, because val loss starts rising (overfitting).
- **The linear baseline is under-trained, so read it as a floor, not a tuned baseline.** It shares the deep models' recipe (augmentation, OneCycle with momentum, early-stopping patience 5). On CIFAR-10 its best epoch is 1 of 6 on every seed, and on MNIST it reaches 0.850, whereas softmax regression on MNIST is commonly reported at about 0.92. A fair rerun would turn augmentation off and use a lower constant LR for `linear`. This does not change the ranking, which is far apart, but the "+X over baseline" gaps above are larger than they would be against a tuned linear model.

## Error analysis

Per-class accuracy and the most frequent confusions for every model are written to `outputs/<run>/per_class.md`, with row-normalised confusion matrices in `figures/`. The interpretation will be written from those files after the runs.

## Limitations

- CIFAR-10 at 32 px is a well-solved benchmark. The point here is the engineering and the controlled comparison, not a state-of-the-art number.
- ResNet-18 sees upsampled 224 px inputs and ~11× more parameters, so "pretrained beats scratch" mixes two effects: pretraining and capacity. The `resnet18` from-scratch ablation (stretch goal) separates them.
- Three seeds give a rough std only. Differences smaller than about 2 std should be treated as ties.
- `cudnn.benchmark` trades bit-exact reproducibility for speed (see above).

## Ethics

Low-risk benchmark data with no people in it. CIFAR-10's scraped images have unclear copyright, so don't redistribute the raw images. The pretrained weights inherit ImageNet's known biases. That does not matter for these classes, but it would for any person-related task.
