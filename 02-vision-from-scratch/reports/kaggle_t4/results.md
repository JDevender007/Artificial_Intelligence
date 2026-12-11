# Results: CIFAR-10 and MNIST on a Kaggle T4

Test set, mean ± std over seeds 0, 1, 2. Every row is parsed from the raw kernel logs in this
folder (`cifar10.log`, `mnist.log`, `abl_*.log`); nothing here is typed by hand.

Run: kernel `devenderj/02-vision-from-scratch`, 2026-12-11 04:53–06:03 UTC, one T4, GPU T4 x1 with
Internet on. The config used is the committed `configs/mnist.yaml` and `configs/cifar10.yaml`:
ResNet-18 at 224 px with batch 64 (the resolution its ImageNet weights were trained at), and
label smoothing 0.1 on the from-scratch CNN.

Reproduce with `python scripts/run_experiment.py --config configs/<config>.yaml` on a GPU.

| dataset | model | test acc | macro-F1 | test loss | params (M) | train min | img/s |
|---|---|---|---|---|---|---|---|
| MNIST | linear (baseline) | 0.8502 ± 0.0041 | 0.8477 ± 0.0046 | 0.5601 ± 0.0049 | 0.01 | 1.7 | 7,704 |
| MNIST | mlp | 0.9883 ± 0.0003 | 0.9882 ± 0.0003 | 0.0367 ± 0.0011 | 0.5 | 1.9 | 7,395 |
| MNIST | cnn | **0.9963 ± 0.0004** | 0.9962 ± 0.0004 | 0.0107 ± 0.0010 | 1.1 | 2.1 | 6,813 |
| CIFAR-10 | linear (baseline) | 0.3266 ± 0.0042 | 0.3101 ± 0.0062 | 1.9625 ± 0.0095 | 0.03 | 0.7 | 6,112 |
| CIFAR-10 | mlp | 0.5752 ± 0.0034 | 0.5697 ± 0.0030 | 1.1887 ± 0.0035 | 1.7 | 3.8 | 5,871 |
| CIFAR-10 | cnn | 0.9068 ± 0.0013 | 0.9066 ± 0.0012 | 0.3321 ± 0.0006 | 1.1 | 4.1 | 5,547 |
| CIFAR-10 | resnet18 (ImageNet-pretrained, 224 px) | **0.9613 ± 0.0017** | 0.9613 ± 0.0017 | 0.1237 ± 0.0046 | 11.2 | 6.7 | 898 |

Ablations (from-scratch CNN, CIFAR-10, 3 seeds; one change each vs the full recipe):

| variant | test acc | Δ vs full | train min | img/s |
|---|---|---|---|---|
| full recipe (aug + OneCycle + AMP) | 0.9068 ± 0.0013 | – | 4.1 | 5,547 |
| no mixed precision (fp32) | 0.9080 ± 0.0032 | +0.1 (tie) | 9.0 | 2,484 |
| no augmentation | 0.8447 ± 0.0380 | −6.2 | 2.5 | 7,270 |
| no OneCycle (constant LR) | 0.8394 ± 0.0199 | −6.7 | 3.6 | 5,266 |
