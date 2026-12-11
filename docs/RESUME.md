# Resume section: AI / ML projects

Every number below is copied from a project's `reports/` folder, through that project's `docs/CAREER.md`. Before editing a number, change it in `reports/` first. Pick 4–6 projects for a one-page resume. The full set is at the end.

## Recommended one-page selection

**AI / ML Engineering Portfolio** — github.com/JDevender007/Artificial_Intelligence (11 projects, CI per project)

- **Open-book QA with RAG + QLoRA** (PyTorch, Transformers, PEFT, BM25/BGE). Built SQuAD 2.0 QA with a leakage-free article split and a retrieval ablation chosen on validation only. A QLoRA fine-tune of Qwen2.5-1.5B raised F1 from 0.257 (plain RAG) to 0.735 ± 0.008 over 3 seeds. Hallucinated answers to unanswerable questions fell from 47% to 5.4%, and answer-supporting citations rose from 38% to 95%.
- **Guarded tool-using agent** (Qwen2.5-7B NF4). 8 tools, with SQL/file/output guardrails enforced in code. On a 30-task eval (2 models × 4 ablations × 3 seeds), tools raised success from 0.244 to 0.878 (bootstrap CI +0.46 to +0.80). Guardrails cut unsafe actions from 7 to 0 at no cost in success.
- **Credit-risk model to production** (LightGBM, MLflow, DVC, FastAPI, Docker, GitHub Actions, Locust). The calibrated model reaches PR-AUC 0.555 vs a 0.498 baseline (ECE 0.009), behind a promotion gate. Load test: p95 740 ms at 20 users with 0/715 failures. A drift drill showed input-PSI monitoring misses a concept shift (ECE 0.013 → 0.142 with 0/19 columns flagged), so the monitor now tracks score PSI.
- **Domain diffusion LoRA** (Stable Diffusion 1.5). Trained on 1,000 CC0 museum specimens for 15 min on a free T4. KID×1000 went from 48.5 to 18.1 and CLIP score rose +1.07 (paired CI [0.83, 1.31]). Showed that the CLIP memorisation check saturates in this domain rather than reporting it as a pass.
- **PPE safety vision** (YOLO26, ByteTrack/BoT-SORT). Test mAP50-95 0.529 ± 0.003 vs 0.227 from scratch, at 4.0 ms/img on a T4. Evaluated tracking with my own unit-tested CLEAR-MOT implementation.
- **Credit-default scoring** (scikit-learn, Optuna, SHAP). Test PR-AUC 0.557 ± 0.001 vs 0.496 for a tuned logistic baseline. Isotonic calibration cut ECE from 0.200 to 0.015. Includes a fairness audit of TPR/FPR gaps by sex and age.

**Skills:** Python, PyTorch, Hugging Face Transformers/PEFT, bitsandbytes, scikit-learn, LightGBM, Stable-Baselines3, Gymnasium, FAISS, FastAPI, Docker, MLflow, DVC, GitHub Actions, pytest, Kaggle/Colab GPUs.
**Methods:** seeded experiments (mean ± std), paired bootstrap CIs, ablations, leakage-safe splits, calibration, error analysis, model cards.

## Why these six

They cover the roles a junior ML/AI engineer is screened for: LLM applications (P7, P8), production MLOps (P11), generative models (P9), computer vision (P3) and classical ML done carefully (P1). Each one also states a negative or limiting result (for example plain RAG below prompting, or the memorisation check saturating). That is the strongest signal the numbers are real.

Swap in a project when the role asks for it:

| Role keyword | Swap in |
|---|---|
| recommender, ranking, retrieval | P6 |
| forecasting, time series, anomaly | P5 |
| reinforcement learning, operations research | P10 |
| deep learning fundamentals, "from scratch" | P2 |
| NLP classification, calibration, latency | P4 |

All headline metrics, their baselines and their test sets are collected in
[`ACCURACY.md`](ACCURACY.md), which `scripts/check_accuracy_doc.py` verifies against
the committed reports.

## All eleven bullets

The full bullets live in each project's `docs/CAREER.md`:

| # | Project | Bullet |
|---|---|---|
| 1 | Credit-risk scoring | [01-credit-risk-scoring/docs/CAREER.md](../01-credit-risk-scoring/docs/CAREER.md) |
| 2 | Vision from scratch | [02-vision-from-scratch/docs/CAREER.md](../02-vision-from-scratch/docs/CAREER.md) |
| 3 | PPE safety vision | [03-ppe-safety-vision/docs/CAREER.md](../03-ppe-safety-vision/docs/CAREER.md) |
| 4 | Intent routing | [04-intent-routing/docs/CAREER.md](../04-intent-routing/docs/CAREER.md) |
| 5 | Load forecasting | [05-load-forecasting/docs/CAREER.md](../05-load-forecasting/docs/CAREER.md) |
| 6 | Two-tower recsys | [06-two-tower-recsys/docs/CAREER.md](../06-two-tower-recsys/docs/CAREER.md) |
| 7 | Open-book QA | [07-openbook-qa/docs/CAREER.md](../07-openbook-qa/docs/CAREER.md) |
| 8 | Guarded tool agent | [08-guarded-tool-agent/docs/CAREER.md](../08-guarded-tool-agent/docs/CAREER.md) |
| 9 | Domain diffusion LoRA | [09-domain-lora/docs/CAREER.md](../09-domain-lora/docs/CAREER.md) |
| 10 | RL inventory control | [10-rl-inventory-control/docs/CAREER.md](../10-rl-inventory-control/docs/CAREER.md) |
| 11 | Credit-risk MLOps | [11-credit-risk-mlops/docs/CAREER.md](../11-credit-risk-mlops/docs/CAREER.md) |
