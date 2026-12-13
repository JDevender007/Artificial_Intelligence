# Model card — PPE detection and per-person compliance (P03)

Last updated 2026-12-13. Covers `ppedet.serving` and the service in `ppedet.api`.

## Model details

| | |
|---|---|
| Task | Object detection (12 classes) plus a rule-based per-person compliance layer |
| Classes | helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest |
| Architecture | Ultralytics YOLO (COCO-pretrained `n` and `s` variants, fine-tuned; a from-scratch `n` is the baseline) |
| Served artifact | an Ultralytics `best.pt` copied to `artifacts/model.pt`, with `artifacts/export.json` holding its SHA-256, git SHA, class map and the training run's metrics |
| Compliance rule | per person: for each of `helmet` and `vest`, one status — `ok` (most of the item box inside the person and in the expected vertical band), `violation` (a `no_<item>` box mostly inside the person), else `unknown`. A violation outranks an ok; a person is `compliant` only if every tracked item is `ok` |
| Thresholds | detector confidence 0.25 by default, IoA 0.5, helmet band 0–35% of person height, vest band 15–75% |
| Licence | **code AGPL-3.0-only; Ultralytics weights are AGPL-3.0.** Training data is the Roboflow *Construction-PPE* dataset — check its licence before redistributing images or weights. No weights are committed |

The compliance layer is deliberately transparent and separate from the detector: it is plain
numpy over boxes, so the rule can be reviewed and tested without a GPU.

## Intended use

* Demonstrating transfer learning, ablation discipline (pretraining / augmentation / freezing /
  model size) and multi-object tracking on a small construction-safety dataset.
* Research on detection-plus-rule pipelines where a human reviews every flag.
* Regression testing of the compliance rule and the HTTP contract.

## Out of scope — do not use it for

* **Automated discipline, firing or penalty decisions.** The rule reports what the model saw in
  one frame; it has no notion of a worker carrying a helmet, a helmet on the ground, or a
  correctly worn vest under an open jacket. `unknown` is a frequent honest answer.
* Live camera safety systems, where a missed violation or a false one has immediate
  consequences, unless a human is in the loop on every frame.
* Any claim about a named individual. No identity model, no face processing, no per-worker
  tracking across sessions.
* Small-object accidents: recall on boxes under 32×32 px is **0.174** (see Limitations), so
  distant workers are largely missed.

## Training data

* Construction-PPE (Roboflow), 680 train / ~140 val images, 12 classes, 200-image test split
  with 2,961 boxes. Reported in `reports/kaggle_t4/data_summary.json`.
* Training: 50 epochs, imgsz 640, batch 16, patience 15, default mosaic/HSV/flip augmentation,
  `deterministic=True` with fixed seeds 0/1/2.
* Class balance is strongly uneven (Person and helmet dominate); the absence classes are the
  rarest and the weakest.

## Metrics

From `reports/kaggle_t4/results.md` — test split, mean ± std over 3 seeds, one Kaggle T4:

| variant | mAP50-95 | mAP50 | precision | recall | ms/img |
|---|---|---|---|---|---|
| scratch_n (baseline) | 0.227 ± 0.008 | 0.449 ± 0.007 | 0.653 ± 0.060 | 0.425 ± 0.010 | 4.3 ± 1.2 |
| **pretrained_n (main)** | **0.529 ± 0.003** | **0.747 ± 0.004** | 0.850 ± 0.001 | 0.687 ± 0.004 | 4.0 ± 0.3 |
| pretrained_n_noaug | 0.471 ± 0.002 | 0.695 ± 0.007 | 0.811 ± 0.012 | 0.642 ± 0.007 | 4.1 ± 0.6 |
| pretrained_n_frozen | 0.514 ± 0.002 | 0.729 ± 0.003 | 0.826 ± 0.002 | 0.671 ± 0.007 | 4.0 ± 0.0 |
| pretrained_s | 0.595 ± 0.001 | 0.810 ± 0.004 | 0.892 ± 0.004 | 0.755 ± 0.005 | 8.8 ± 0.4 |

Seeds 0/1/2 were trained independently; the exact seed spread is in the report. A served
checkpoint is **one seed**, so its own numbers are the ones `/model` reports (copied from that
run), not the 3-seed mean.

Tracking (`reports/kaggle_t4/tracking.md`), main model on synthetic sequences: ByteTrack
MOTA 0.983 on Person with 0 ID switches; BoT-SORT the same MOTA with a tighter MOTP (0.965 vs
0.943) but twice the identity switches on all classes. ByteTrack is the default.

## Limitations

* **Small objects dominate the error.** Recall is 0.174 on boxes < 32² px, 0.672 on medium,
  0.950 on large (`reports/kaggle_t4/error_analysis.md`). Distant workers are missed.
* **Absence classes are confused with their presence twin** (no_boots→boots 36,
  no_helmet→helmet 14, no_vest→vest 13, no_gloves→gloves 7). That is the dangerous direction: a
  violation can be reported as compliant. This is why every alert needs a human.
* **The scratch baseline is under-trained**, not proven worse: its val mAP50-95 was still
  rising at epoch 49. The ×2.3 gap is partly budget, partly pretraining.
* **Tracking numbers are an upper bound** — the synthetic sequences have no occlusion between
  people.
* Per-person compliance is only as good as the detection: if the vest is not detected, the
  status is `unknown`, not `ok`.

## Ethical considerations

This is the highest-risk project in the repository. A detector that emits "non_compliant" is
easy to wire into a system that penalises a worker, and the error analysis shows it makes
exactly the mistake that hurts people (missing a violation). The API therefore returns the
disclaimer on every response, `unknown` is a first-class output, and the model card states the
small-object and confusion failures explicitly. Do not use it to evaluate people. No images are
stored; logs record counts and person-level status tallies only.

Licensing: Ultralytics is AGPL-3.0. Serving this model over a network makes the AGPL's source
obligation relevant; treat that as unresolved until reviewed.

## Maintenance

* Export: `python scripts/export_model.py --weights <best.pt> --metrics reports/kaggle_t4/results.json`.
* Re-verify the rule: `pytest tests/test_compliance.py tests/test_serving_api.py`.
* The compliance thresholds (`ITEM_BANDS`, IoA) are constants in `ppedet/compliance.py`; changing
  them changes the meaning of every reported status and needs a new audit.
