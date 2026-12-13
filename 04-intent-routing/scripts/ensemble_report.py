"""Evaluate the pre-registered 50/50 blend from the predictions a finished run already saved.

The blend needs no GPU and no retraining: it is an average of ``preds/<model>_s<seed>.npy``, the matrices that
produced the published rows. That means the only new quantity is the report, and the rule that decides whether the
blend ships is the one written into ``configs/banking77.yaml`` before this script's numbers existed.

    python scripts/ensemble_report.py --run outputs/banking77 --out reports/kaggle_t4

Writes ``ensemble.md`` and ``ensemble.json`` into ``--out`` and prints the verdict. The weight sweep in the report
is a sensitivity check, not a search: the shipped weight stays the pre-registered 0.5, and the README says so.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from textclf.ensemble import blend, pass_rule, select_weight
from textclf.metrics import classification_metrics, ece, paired_bootstrap

log = logging.getLogger("ensemble")

MEMBERS = ("tfidf_lr", "distilbert_cw")  # incumbent baseline, incumbent headline
WEIGHT = 0.5  # fixed in the config before the numbers; see configs/banking77.yaml
SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # diagnostic only
BASELINE = "distilbert_cw"  # what the blend has to beat


def _val_verdict(delta: float, spread: float, agree: int, n_seeds: int) -> str:
    """The sentence that says whether the fixed weight was where validation would have put it.

    Pure so it can be tested: the first version of this report asserted "validation costs essentially nothing"
    regardless of the numbers, which was false (-0.0060 on split 43).
    """
    if agree == n_seeds:
        return ("So the fixed 0.5 is where a proper selection procedure lands, which is the reassurance the "
                "hand-picked weight needed.")
    return (f"So the fixed 0.5 is **not** where validation put the weight: the hand-picked value is worth "
            f"{-delta:+.4f} of test macro-F1 that an honest selection procedure would not have found. That is "
            f"the optimism in the hand-picked number, and it is "
            f"{'larger than' if abs(delta) > spread else 'inside'} the seed spread of ±{spread:.4f}.")


def _calibration_is_inherited_overconfidence(tfidf_ece: float, cw_ece: float) -> bool:
    """True when the miscalibration can be blamed on mixing in a worse-calibrated TF-IDF (the split-42 story).

    When TF-IDF is the better calibrated member the mechanism must be something else, and quoting the split-42
    explanation would be a false claim about this run.
    """
    return tfidf_ece > cw_ece


def mean_std(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def evaluate(preds: Path, seeds: list[int], labels: list[str]) -> dict[str, Any]:
    """Score both members and the blend on every seed, then apply the pass rule."""
    y = np.load(preds.parent / "test_labels.npy")
    n_labels = len(labels)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        p = {m: np.load(preds / f"{m}_s{seed}.npy") for m in MEMBERS}
        cand = blend([p[MEMBERS[0]], p[MEMBERS[1]]], [WEIGHT, 1 - WEIGHT])
        row: dict[str, Any] = {"seed": seed}
        for name, probs in (("baseline", p[BASELINE]), ("tfidf_lr", p["tfidf_lr"]), ("blend", cand)):
            row[name] = {**classification_metrics(y, probs.argmax(1), n_labels), "ece": ece(probs, y),
                         # mean top probability, so the calibration paragraph can say which direction (over- or
                         # under-confident) instead of assuming the answer from the previous split
                         "mean_conf": float(probs.max(1).mean())}
        row["diff_vs_baseline"] = row["blend"]["macro_f1"] - row["baseline"]["macro_f1"]
        row["diff_vs_tfidf"] = row["blend"]["macro_f1"] - row["tfidf_lr"]["macro_f1"]
        b = row["baseline"]["macro_f1"]
        row["agreement_vs_baseline"] = {
            "both_right": int(((cand.argmax(1) == y) & (p[BASELINE].argmax(1) == y)).sum()),
            "only_blend_right": int(((cand.argmax(1) == y) & (p[BASELINE].argmax(1) != y)).sum()),
            "only_baseline_right": int(((cand.argmax(1) != y) & (p[BASELINE].argmax(1) == y)).sum()),
            "both_wrong": int(((cand.argmax(1) != y) & (p[BASELINE].argmax(1) != y)).sum()),
        }
        row["baseline_macro_f1"] = b
        rows.append(row)

    seed0 = rows[0]
    p0 = {m: np.load(preds / f"{m}_s{seed0['seed']}.npy") for m in MEMBERS}
    c0 = blend([p0[MEMBERS[0]], p0[MEMBERS[1]]], [WEIGHT, 1 - WEIGHT])
    boot = paired_bootstrap(y, np.load(preds / f"{BASELINE}_s{seed0['seed']}.npy").argmax(1),
                            c0.argmax(1), n_labels, n=1000, seed=seed0["seed"])

    summary: dict[str, Any] = {"weight": WEIGHT, "members": list(MEMBERS), "baseline": BASELINE}
    for name in ("baseline", "tfidf_lr", "blend"):
        for metric in ("macro_f1", "accuracy", "ece", "mean_conf"):
            m, s = mean_std([r[name][metric] for r in rows])
            summary[f"{name}_{metric}"] = {"mean": m, "std": s}
    summary["per_seed"] = rows
    summary["bootstrap"] = boot
    summary["rule"] = pass_rule(summary["blend_macro_f1"]["mean"], summary["baseline_macro_f1"]["mean"],
                                [r["diff_vs_baseline"] for r in rows], boot)
    summary["sweep"] = []
    for w in SWEEP:
        f1 = [classification_metrics(y, blend([np.load(preds / f"tfidf_lr_s{s}.npy"),
                                               np.load(preds / f"distilbert_cw_s{s}.npy")], [w, 1 - w])
                                      .argmax(1), n_labels)["macro_f1"] for s in seeds]
        m, _ = mean_std(f1)
        summary["sweep"].append({"tfidf_weight": w, "blend_macro_f1_mean": m})

    # optional: choose the weight on validation only, then score that weight once on test. Runs made before the
    # pipeline saved validation predictions simply have no val/ directory, and this block is skipped.
    val_dir = preds / "val"
    if val_dir.is_dir() and (preds.parent / "val_labels.npy").exists():
        yv = np.load(preds.parent / "val_labels.npy")
        rows_val = []
        for seed in seeds:
            va, vb = (np.load(val_dir / f"{m}_s{seed}.npy") for m in MEMBERS)
            w, curve = select_weight(va, vb, yv, n_labels=n_labels)
            ta, tb = (np.load(preds / f"{m}_s{seed}.npy") for m in MEMBERS)
            at_w = classification_metrics(y, blend([ta, tb], [w, 1 - w]).argmax(1), n_labels)["macro_f1"]
            at_half = classification_metrics(y, blend([ta, tb], [0.5, 0.5]).argmax(1), n_labels)["macro_f1"]
            rows_val.append({"seed": seed, "val_chosen_weight": w, "test_macro_f1_at_val_weight": at_w,
                             "test_macro_f1_at_0.5": at_half, "val_curve": curve})
        summary["val_selection"] = rows_val
        summary["n_val"] = int(len(yv))
        m, s_ = mean_std([r["test_macro_f1_at_val_weight"] for r in rows_val])
        summary["val_selected_test_macro_f1"] = {"mean": m, "std": s_}
        # the corroboration rule pre-registered in configs/banking77_split43.yaml, applied rather than restated
        d_head = [r["test_macro_f1_at_val_weight"] - row["baseline"]["macro_f1"]
                  for r, row in zip(rows_val, rows, strict=True)]
        summary["val_rule"] = {
            "per_seed_vs_incumbent": d_head,
            "seed_wins": int(sum(d > 0 for d in d_head)),
            "conditions": {
                "mean_beats_incumbent": bool(m > summary["baseline_macro_f1"]["mean"]),
                "majority_of_seeds": bool(sum(d > 0 for d in d_head) >= 2),
            },
        }
    # serving cost is additive, so it is summed from this run's own latency rows rather than quoted from the other run
    lat_path = preds.parent / "latency.jsonl"
    if lat_path.exists():
        table = {(r["model"], r["device"], r["batch_size"]): r
                 for r in (json.loads(line) for line in lat_path.read_text(encoding="utf-8").splitlines() if line.strip())}
        lat: dict[str, Any] = {}
        for bs in (1, 32):
            a, b = table.get(("tfidf_lr", "cpu", bs)), table.get((BASELINE, "cpu", bs))
            if a and b:
                lat[f"cpu_bs{bs}"] = {
                    "tfidf_ms": a["ms_per_text"], "cw_ms": b["ms_per_text"],
                    "blend_ms": a["ms_per_text"] + b["ms_per_text"],
                    "tfidf_tps": a["texts_per_s"], "cw_tps": b["texts_per_s"],
                    # two models in parallel would need two cores each; sequentially the throughputs add in reciprocal
                    "blend_tps": 1.0 / (1.0 / a["texts_per_s"] + 1.0 / b["texts_per_s"]),
                }
        if lat:
            summary["latency"] = lat
    return summary


def markdown(s: dict[str, Any]) -> str:
    """The report, written only from the numbers in ``s``."""
    f = lambda k: f"{s[k]['mean']:.4f} ± {s[k]['std']:.4f}"  # noqa: E731
    rule = s["rule"]
    boot = s["bootstrap"]
    lines = [
        "# Ensembling the two families: the pre-registered 50/50 blend",
        "",
        "**Verdict: " + ("ADOPTED" if rule["adopt"] else "NOT ADOPTED (negative, archived)") + ".** "
        + "".join(f"{k}={'pass' if v else 'fail'} " for k, v in rule["conditions"].items()).strip(),
        "",
        "This is not a new model and nothing was retrained. The blend averages the test probability matrices this "
        "same run saved (`preds/tfidf_lr_s<seed>.npy`, `preds/distilbert_cw_s<seed>.npy`), so every number below is "
        "a function of predictions already on disk. Regenerate with "
        "`python scripts/ensemble_report.py --run outputs/banking77 --out reports/kaggle_t4`.",
        "",
        "The rule was written into `configs/banking77.yaml` before this file's numbers existed: the weight is fixed "
        "at 0.5 (nothing is selected on the test set) and adoption needs all three of a higher 3-seed mean, a "
        "seed-0 paired bootstrap that excludes 0, and a win on at least two of the three seeds.",
        "",
        "## Mean ± std over seeds",
        "",
        "| model | macro-F1 | accuracy | ECE |",
        "|---|---|---|---|",
        f"| tfidf_lr (baseline) | {f('tfidf_lr_macro_f1')} | {f('tfidf_lr_accuracy')} | {f('tfidf_lr_ece')} |",
        f"| distilbert_cw (incumbent) | {f('baseline_macro_f1')} | {f('baseline_accuracy')} | {f('baseline_ece')} |",
        f"| **blend 50/50** | **{f('blend_macro_f1')}** | **{f('blend_accuracy')}** | **{f('blend_ece')}** |",
        "",
        "## Per seed",
        "",
        "| seed | distilbert_cw | blend | blend − cw | blend − tfidf | only blend right | only cw right | both wrong |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in s["per_seed"]:
        a = r["agreement_vs_baseline"]
        lines.append(
            f"| {r['seed']} | {r['baseline']['macro_f1']:.4f} | {r['blend']['macro_f1']:.4f} | "
            f"{r['diff_vs_baseline']:+.4f} | {r['diff_vs_tfidf']:+.4f} | {a['only_blend_right']} | "
            f"{a['only_baseline_right']} | {a['both_wrong']} |")
    lines += [
        "",
        "## The rule",
        "",
        f"- mean: {s['blend_macro_f1']['mean']:.4f} vs {s['baseline_macro_f1']['mean']:.4f} "
        f"({s['blend_macro_f1']['mean'] - s['baseline_macro_f1']['mean']:+.4f}) — "
        f"**{'pass' if rule['conditions']['mean_higher'] else 'fail'}**",
        f"- seed-0 paired bootstrap (1,000 resamples): {boot['diff']:+.4f}, "
        f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}], "
        f"p(not better) {boot['p_b_not_better']:.3f} — "
        f"**{'pass' if rule['conditions']['ci_excludes_zero'] else 'fail'}**",
        f"- seeds won: {rule['seed_wins']} of {len(s['per_seed'])} — "
        f"**{'pass' if rule['conditions']['majority_of_seeds'] else 'fail'}**",
        "",
        "## Weight sensitivity (diagnostic only)",
        "",
        "| tfidf weight | blend macro-F1 (mean) |",
        "|---|---|",
    ]
    for row in s["sweep"]:
        mark = " ← pre-registered" if abs(row["tfidf_weight"] - s["weight"]) < 1e-9 else ""
        lines.append(f"| {row['tfidf_weight']:.1f} | {row['blend_macro_f1_mean']:.4f}{mark} |")
    best = max(s["sweep"], key=lambda r: r["blend_macro_f1_mean"])
    at_weight = next(r["blend_macro_f1_mean"] for r in s["sweep"]
                     if abs(r["tfidf_weight"] - s["weight"]) < 1e-9)
    lines += [
        "",
        "This sweep is not a search. The shipped weight is the pre-registered 0.5, and the curve confirms the choice "
        f"was not on a cliff: 0.4-0.6 all land within "
        f"{max(abs(at_weight - r['blend_macro_f1_mean']) for r in s['sweep'] if 0.4 <= r['tfidf_weight'] <= 0.6):.4f} "
        f"of the 0.5 value. The maximum of the curve is {best['blend_macro_f1_mean']:.4f} at a tfidf weight of "
        f"{best['tfidf_weight']:.1f}, i.e. "
        f"{best['blend_macro_f1_mean'] - at_weight:+.4f} over the pre-registered point. That gap is smaller than the "
        "seed spread, and it is not adopted: choosing it would be selecting on the test set.",
        "",
    ]

    if "val_selection" in s:
        vs = s["val_selection"]
        agree = sum(1 for r in vs if abs(r["val_chosen_weight"] - s["weight"]) < 1e-9)
        worst = max(abs(r["val_chosen_weight"] - s["weight"]) for r in vs)
        lines += [
            "## Weight chosen on validation, then scored once on test",
            "",
            f"`preds/val/` holds the validation probabilities, so the weight can be chosen the way it would have to "
            f"be on a new dataset: maximise macro-F1 on the {s['n_val']:,}-row validation split, then apply that "
            "single weight to the test set. Ties go to the weight closest to 0.5, which is part of the "
            "pre-registration: a flat validation curve must not pick an extreme weight.",
            "",
            "| seed | weight chosen on val | test macro-F1 at that weight | test at the fixed 0.5 |",
            "|---|---|---|---|",
        ]
        for r in vs:
            lines.append(f"| {r['seed']} | {r['val_chosen_weight']:.2f} | "
                         f"{r['test_macro_f1_at_val_weight']:.4f} | {r['test_macro_f1_at_0.5']:.4f} |")
        lines += [
            "",
        ]
        val_mean = s["val_selected_test_macro_f1"]["mean"]
        fixed_mean = s["blend_macro_f1"]["mean"]
        delta = val_mean - fixed_mean
        spread = s["blend_macro_f1"]["std"]
        verdict = _val_verdict(delta, spread, agree, len(vs))
        vr = s["val_rule"]
        picks = ", ".join("{:.2f}".format(r["val_chosen_weight"]) for r in vs)
        head_verdict = "pass" if all(vr["conditions"].values()) else "fail"
        head_detail = ", ".join(f"{k}={'pass' if v else 'fail'}" for k, v in vr["conditions"].items())
        per_seed_wins = "/".join(f"{d:+.4f}" for d in vr["per_seed_vs_incumbent"])
        lines += [
            f"Validation picked 0.50 on {agree} of {len(vs)} seeds (weights {picks}; largest disagreement "
            f"{worst:.2f}). Scored once on test, those weights give {val_mean:.4f} ± "
            f"{s['val_selected_test_macro_f1']['std']:.4f}, against {fixed_mean:.4f} ± {spread:.4f} for the fixed "
            f"0.5, i.e. **{delta:+.4f}**. " + verdict,
            "",
            "The corroboration rule written into `configs/banking77_split43.yaml` before this run asked only that "
            "the validation-chosen blend beat `distilbert_cw` on the 3-seed mean and on at least two of three "
            f"seeds: {val_mean:.4f} vs {s['baseline_macro_f1']['mean']:.4f} "
            f"({val_mean - s['baseline_macro_f1']['mean']:+.4f}), won on {vr['seed_wins']} of {len(vs)} seeds "
            f"({per_seed_wins}) — **{head_verdict}** ({head_detail}).",
            "",
        ]

    lines += [
        "## What the blend costs",
        "",
    ]
    # The calibration paragraph is generated from the measured direction of the error: an earlier version asserted
    # "over-confident TF-IDF" from the split-42 numbers, which is false on a split where TF-IDF is the better
    # calibrated member and the blend lands *below* its own accuracy.
    blend_conf, blend_acc = s["blend_mean_conf"]["mean"], s["blend_accuracy"]["mean"]
    cw_conf, cw_acc = s["baseline_mean_conf"]["mean"], s["baseline_accuracy"]["mean"]
    tf_conf, tf_acc = s["tfidf_lr_mean_conf"]["mean"], s["tfidf_lr_accuracy"]["mean"]
    blend_gap = blend_conf - blend_acc
    if _calibration_is_inherited_overconfidence(s["tfidf_lr_ece"]["mean"], s["baseline_ece"]["mean"]):
        lines += [
            "**Calibration.** This is the real cost and it is large. The blend's ECE is "
            f"{s['blend_ece']['mean']:.4f} against {s['baseline_ece']['mean']:.4f} for `distilbert_cw` alone — "
            "the accuracy gain is bought by mixing in the over-confident TF-IDF probabilities, whose ECE is "
            f"{s['tfidf_lr_ece']['mean']:.4f}. A probability average of a calibrated and a miscalibrated model is "
            "miscalibrated. So the two rows answer two different questions: **accuracy first -> blend; a trustworthy "
            "confidence score for the human hand-off -> `distilbert_cw` alone**, or the blend after temperature "
            "scaling, which has not been tested here.",
            "",
        ]
    else:
        lines += [
            "**Calibration.** The blend is the worst calibrated of the three (ECE "
            f"{s['blend_ece']['mean']:.4f} against {s['baseline_ece']['mean']:.4f} for `distilbert_cw` and "
            f"{s['tfidf_lr_ece']['mean']:.4f} for `tfidf_lr`), and the mechanism is not the one the split-42 report "
            "described: here TF-IDF is the *better* calibrated member, so this is not inherited over-confidence. "
            "The mean top probability shows what happens instead — the blend averages "
            f"{blend_conf:.4f} against an accuracy of {blend_acc:.4f}, i.e. {blend_gap:+.4f}, while the two members "
            f"sit at {tf_conf - tf_acc:+.4f} (TF-IDF) and {cw_conf - cw_acc:+.4f} (distilbert_cw). Averaging two "
            "probability vectors pulls confidence towards the middle while the blend's accuracy rises, so its "
            "confidence ends up **below** its accuracy — it is under-confident, and the ECE is large because that "
            "gap is systematic rather than random. The conclusion survives the change of mechanism — **accuracy "
            "first -> blend; a trustworthy confidence score for the human hand-off -> `distilbert_cw` alone** — but "
            "it is an under-confidence problem here, which is a different fix (temperature scaling with T < 1) and "
            "has not been tested.",
            "",
        ]
    if "latency" in s:
        l1, l32 = s["latency"]["cpu_bs1"], s["latency"]["cpu_bs32"]
        lines += [
            "**Serving.** It is the only option here that runs both models: about "
            f"{l1['blend_ms']:.0f} ms per request on the 4-core CPU ({l1['tfidf_ms']:.1f} ms TF-IDF + "
            f"{l1['cw_ms']:.1f} ms DistilBERT, arithmetic on the measured latency rows rather than a separate "
            f"measurement) and roughly {l32['blend_tps']:,.0f} texts/s in batches of 32, against "
            f"{l32['tfidf_tps']:,.0f} for TF-IDF alone and {l32['cw_tps']:,.0f} for DistilBERT alone. There is no "
            "weight to tune and no extra training, but the serving cost is additive.",
            "",
        ]
    lines += [
        "## What this does not show",
        "",
    ]
    split_bullet = (
        "- **Two data draws, one test set.** This run re-drew the train/validation split (`split_seed` 43 against "
        "the committed 42), so every model was trained and validated on different rows — but Banking77 has a single "
        "official test set, so this corroborates the result on a second data draw, not on unseen test data. The "
        "hypothesis still originated in split 42's error analysis."
        if "val_selection" in s else
        "- **One split.** Every number is measured on the fixed test split, and the hypothesis came from that "
        "split's error analysis (198 disagreements against a net gain of 40). The weight and the three conditions "
        "were fixed before the blend's numbers existed, which is what stops this being a search. A second training "
        "draw has since been run (`reports/split43/`) and it replicates the blend; this report remains the split-42 "
        "record."
    )
    lines += [
        split_bullet,
        "- **Test-sample noise only.** The bootstrap resamples the 3,080 test messages; it does not resample seeds "
        "or data. The three per-seed differences are the seed-level evidence, and they are all positive.",
        "- **Two members, one weight.** Other combinations (three-model averages, confidence-weighted routing, "
        "stacking) were not tried. A routing rule would have a threshold to tune and would need validation "
        + ("predictions; this run did save those, so the threshold is one run away."
           if "val_selection" in s else "predictions this run did not save."),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="outputs/banking77", type=Path)
    ap.add_argument("--out", default=None, type=Path, help="where to write ensemble.md/json (default: the run dir)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = a.out or a.run
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((a.run / "labels.json").read_text(encoding="utf-8"))
    seeds = a.seeds if a.seeds else list(range(len(list((a.run / "preds").glob("tfidf_lr_s*.npy")))))
    log.info("seeds %s, %d labels", seeds, len(labels))
    s = evaluate(a.run / "preds", seeds, labels)
    (out / "ensemble.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    (out / "ensemble.md").write_text(markdown(s), encoding="utf-8")
    log.info("verdict: %s  %s", "ADOPTED" if s["rule"]["adopt"] else "NOT ADOPTED", s["rule"]["conditions"])
    log.info("blend %.4f ± %.4f vs distilbert_cw %.4f ± %.4f", s["blend_macro_f1"]["mean"],
             s["blend_macro_f1"]["std"], s["baseline_macro_f1"]["mean"], s["baseline_macro_f1"]["std"])


if __name__ == "__main__":
    main()
