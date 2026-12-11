# Resume, LinkedIn, repo name

**GitHub location:** `JDevender007/Artificial_Intelligence/02-vision-from-scratch` (monorepo). Standalone name if split out: `vision-from-scratch`

## Resume bullet (numbers from `reports/*/results.md`)

- Implemented an MLP and CNN from scratch in PyTorch (custom linear layer, hand-written training loop with fp16 mixed precision, OneCycle LR, early stopping, resumable checkpoints, TensorBoard). Reached **90.7 ± 0.13%** CIFAR-10 test accuracy with 1.15M parameters, vs 57.5% for an MLP and 96.1% for a fine-tuned ResNet-18 (3 seeds, Kaggle T4).
- Ran ablations showing augmentation adds **6.2** points, the OneCycle schedule adds **6.7**, and mixed precision gives **2.2×** throughput at equal accuracy. 35 pytest tests run on CPU in GitHub Actions.

## LinkedIn post draft

> Project 2/11 of my AI-engineering portfolio: **deep learning without the training wheels**.
>
> I wrote the linear layer (`x @ W.T + b`) and the whole training loop myself in PyTorch: mixed precision, OneCycle LR, early stopping, checkpoint resume, TensorBoard. Then I compared:
> - softmax regression floor: **32.7%** (under-tuned; see README)
> - my MLP: **57.5%**
> - my 1.15M-param CNN: **90.7%**
> - pretrained ResNet-18 fine-tune: **96.1%**
>
> All on CIFAR-10, as mean ± std over 3 seeds.
>
> Biggest lesson: **the training recipe is worth as much as the architecture: removing augmentation costs 6 points and removing the LR schedule costs 7**.
>
> Code: https://github.com/JDevender007/Artificial_Intelligence/tree/main/02-vision-from-scratch  #DeepLearning #PyTorch #ComputerVision
