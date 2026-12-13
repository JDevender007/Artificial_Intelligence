from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from textclf.baselines import fit_majority, fit_tfidf_lr
from textclf.bert import class_weights, linear_warmup_lambda
from textclf.config import load_config
from textclf.ensemble import blend, pass_rule, select_weight
from textclf.experiment import error_analysis, error_markdown, run_experiment
from textclf.latency import measure
from textclf.utils import read_jsonl


def test_majority_predicts_most_frequent() -> None:
    y = np.array([2, 2, 1])
    p = fit_majority(["a", "b", "c"], y, 4).model.predict_proba(["x", "y"])
    assert p.shape == (2, 4) and (p.argmax(1) == 2).all() and p[:, [0, 3]].sum() == 0


def test_tfidf_learns_templates(splits) -> None:
    cfg = load_config(None, ["tfidf.c_grid=[1.0, 10.0]"]).tfidf
    r = fit_tfidf_lr(cfg, splits.train.text.tolist(), splits.train.label.to_numpy(), splits.val.text.tolist(),
                     splits.val.label.to_numpy(), 3, 0)
    assert r.info["C"] in (1.0, 10.0) and r.info["val_macro_f1"] == pytest.approx(1.0)
    probs = r.model.predict_proba(splits.test.text.tolist())
    assert np.allclose(probs.sum(1), 1) and (probs.argmax(1) == splits.test.label.to_numpy()).all()
    with pytest.raises(ValueError):
        r.model.to("cuda")


def test_warmup_schedule() -> None:
    f = linear_warmup_lambda(total_steps=10, warmup_steps=2)
    assert [round(f(s), 3) for s in (0, 1, 2, 6, 10)] == [0.5, 1.0, 1.0, 0.5, 0.0]


def test_class_weights_are_inverse_frequency() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 2])
    w = class_weights(y, 4)
    assert w[3] == 0.0  # absent from training: it cannot be learned from this split either way
    assert w[0] < w[1] < w[2]  # rarer class, larger weight
    assert w[2] / w[1] == pytest.approx(2.0)  # half the rows, twice the weight
    assert w[:3].mean() == pytest.approx(1.0)  # normalised, so the loss scale (and lr) is unchanged


def test_latency_measure_counts() -> None:
    r = measure(lambda b: [len(t) for t in b], [f"t{i}" for i in range(10)], batch_size=4, warmup=1)
    assert r["requests"] == 2 and r["batch_size"] == 4 and r["ms_per_text"] >= 0  # partial chunk dropped


def test_end_to_end_resumable(tmp_path: Path, splits) -> None:
    cfg = load_config(None, [f"output_dir={tmp_path.as_posix()}", "models=[majority, tfidf_lr]", "seeds=[0, 1]",
                             "tfidf.c_grid=[5.0]", "n_bootstrap=20", "latency.n_texts=8", "latency.batch_sizes=[1]"])
    out = run_experiment(cfg, splits)
    rows = read_jsonl(out / "results.jsonl")
    assert [(r["model"], r["seed"]) for r in rows] == [("majority", 0), ("majority", 1), ("tfidf_lr", 0),
                                                         ("tfidf_lr", 1)]
    tf = [r for r in rows if r["model"] == "tfidf_lr"]
    assert all(r["macro_f1"] == pytest.approx(1.0) for r in tf)
    for f in ("results.md", "per_class.md", "error_analysis.md", "latency.md", "MODEL_CARD.md", "data_summary.md"):
        assert (out / f).stat().st_size > 0, f
    assert "| tfidf_lr | 1.000 ± 0.000 |" in (out / "results.md").read_text(encoding="utf-8")
    assert (out / "models" / "tfidf_lr.joblib").exists()
    # validation probabilities are saved so a blend weight can be chosen on validation, never on test
    assert (out / "preds" / "val" / "tfidf_lr_s0.npy").exists() and (out / "val_labels.npy").exists()
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Banking77" in card and "Gain over the TF-IDF baseline" not in card  # no BERT -> no comparison line
    run_experiment(cfg, splits)  # second call skips everything
    assert len(read_jsonl(out / "results.jsonl")) == 4


def test_variant_bootstrap_needs_a_second_comparison(splits) -> None:
    """With only the two DistilBERT variants there is one comparison, so it must not be printed twice."""
    cfg = load_config(None, ["models=[distilbert, distilbert_cw]", "n_bootstrap=20"])
    probs = np.random.default_rng(0).random((len(splits.test), len(splits.labels))).astype(np.float32)
    ea = error_analysis(splits, {"distilbert": probs, "distilbert_cw": probs}, cfg, seed=0)
    assert ea["main"] == "distilbert_cw" and ea["baseline"] == "distilbert"
    assert "bootstrap" in ea and "variant_bootstrap" not in ea
    assert error_markdown(ea).count("**Paired bootstrap**") == 1


def test_blend_is_a_normalised_average() -> None:
    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    b = np.array([[0.1, 0.1, 0.8], [0.6, 0.3, 0.1]])
    eq = blend([a, b])
    assert np.allclose(eq.sum(1), 1) and np.allclose(eq[0], [0.4, 0.15, 0.45])
    assert np.allclose(blend([a, b], [1, 1]), blend([a, b], [0.5, 0.5]))  # weights are normalised
    assert np.allclose(blend([a, b], [1, 0]), a)  # a corner of the simplex is a member
    assert (blend([a, b], [0.9, 0.1]).argmax(1) == a.argmax(1)).all()


def test_blend_rejects_mismatched_input() -> None:
    a = np.zeros((2, 3))
    with pytest.raises(ValueError, match="one shape"):
        blend([a, np.zeros((2, 4))])
    with pytest.raises(ValueError, match="weights"):
        blend([a, a], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        blend([a, a], [-1.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        blend([a, a], [0.0, 0.0])
    with pytest.raises(ValueError, match="at least one"):
        blend([])


def test_pass_rule_needs_all_three_conditions() -> None:
    boot = {"ci_low": 0.002, "ci_high": 0.011}
    assert pass_rule(0.934, 0.926, [0.006, 0.008, 0.011], boot)["adopt"] is True
    # a higher mean carried by one seed is not enough - the lesson from distilbert_cw
    one_seed = pass_rule(0.934, 0.926, [0.030, -0.002, -0.003], boot)
    assert one_seed["adopt"] is False and one_seed["conditions"]["majority_of_seeds"] is False
    assert one_seed["seed_wins"] == 1
    # a CI that touches zero fails even when every seed wins
    assert pass_rule(0.934, 0.926, [0.006, 0.008, 0.011], {"ci_low": 0.0, "ci_high": 0.011})["adopt"] is False
    # so does a lower mean with a positive CI, which cannot co-occur in practice but must not pass either
    assert pass_rule(0.920, 0.926, [0.006, 0.008, 0.011], boot)["adopt"] is False


def test_select_weight_uses_validation_and_breaks_ties_towards_half() -> None:
    y = np.array([0, 1, 2, 0, 1, 2])
    good = np.eye(3, dtype=np.float64)[y]  # correct on every row
    bad = np.eye(3, dtype=np.float64)[(y + 1) % 3]  # wrong on every row
    w, curve = select_weight(bad, good, y, grid=(0.1, 0.5, 0.9))
    assert len(curve) == 3 and curve[0]["macro_f1"] > curve[-1]["macro_f1"]
    assert w == 0.1  # weight goes to the first argument, so the member that is wrong must get the small weight
    # identical members: the curve is flat, so the tie-break must return 0.5 rather than an edge of the grid
    w_tie, curve_tie = select_weight(good, good, y, grid=(0.1, 0.5, 0.9))
    assert w_tie == 0.5 and len({r["macro_f1"] for r in curve_tie}) == 1


def _ensemble_report_module():
    """Import scripts/ensemble_report.py by path; it is a script, not part of the installed package."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "ensemble_report.py"
    spec = importlib.util.spec_from_file_location("ensemble_report_under_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_val_verdict_does_not_claim_agreement_it_did_not_get() -> None:
    """Regression: the report once printed "costs essentially nothing" while validation had picked 0.35."""
    rep = _ensemble_report_module()
    # all seeds agree on 0.5 - the reassuring sentence
    assert "where a proper selection procedure lands" in rep._val_verdict(0.000, 0.0025, 3, 3) \
        or "hand-picked weight needed" in rep._val_verdict(0.0, 0.0025, 3, 3)
    # split 43's actual outcome: validation never picked 0.5 and the hand-picked weight was worth +0.0060
    text = rep._val_verdict(-0.0060, 0.0025, 0, 3)
    assert "costs essentially nothing" not in text
    assert "**not** where validation put the weight" in text
    assert "+0.0060" in text and "larger than" in text
    # a small positive delta stays inside the seed spread and must say so
    assert "inside the seed spread" in rep._val_verdict(+0.0010, 0.0025, 0, 3)


def test_calibration_branch_follows_the_measured_ece_order() -> None:
    """Regression: the report called TF-IDF over-confident on a split where it was the better calibrated member."""
    rep = _ensemble_report_module()
    assert rep._calibration_is_inherited_overconfidence(0.0632, 0.0215) is True   # split 42
    assert rep._calibration_is_inherited_overconfidence(0.0148, 0.0251) is False  # split 43


