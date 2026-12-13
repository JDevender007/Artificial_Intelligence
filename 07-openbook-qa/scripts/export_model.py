"""Build the serving artifact and measure it through the serving class.

    python scripts/export_model.py --config configs/serve.yaml     # -> artifacts/ (~1.5 MB, ~30 s)

The artifact is the SQuAD 2.0 **dev** corpus chunked with the setup the committed run chose on
validation (``window``, 100 words / 25 overlap, BM25), plus the abstention threshold. Both are
rebuilt from the same config the report used, so a clean checkout can serve the same corpus without
any checkpoint: BM25 needs no weights, and the served reader is the deterministic extractive
baseline in ``ragqa.serving`` (the Qwen2.5 + QLoRA generator is not in git).

Everything written to ``metrics.json`` is measured here through ``RagService`` - the same code path
the API calls - not copied from the report. The committed retrieval row is included next to it for
comparison, unedited.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ragqa import __version__
from ragqa.chunking import SupportIndex, make_chunks
from ragqa.config import DataConfig
from ragqa.data import build_dataset
from ragqa.metrics import contains, mrr_at_k, recall_at_k, squad_em, squad_f1
from ragqa.serving import POOL, RagService
from ragqa.utils import get_logger, set_seed, write_json

log = get_logger()

DEFAULTS: dict[str, Any] = {
    "output_dir": "artifacts",
    "data": {"raw_dir": "data/raw", "n_val_articles": 8, "n_val_questions": 300, "n_test_questions": 1000,
             "n_train_examples": 1, "split_seed": 0},
    "retrieval": {"chunker": "window", "window_words": 100, "window_overlap": 25, "k_context": 5, "ks": [1, 5, 20]},
    "threshold": {"grid": [0.0, 6.0, 0.01], "min_coverage": 0.85},
}

# Copied unedited from reports/kaggle_t4/squad/retrieval.md (window + bm25 rows, answerable only).
COMMITTED_RETRIEVAL = {
    "val": {"recall@1": 0.754, "recall@5": 0.904, "recall@20": 0.946, "mrr@10": 0.816},
    "test": {"recall@1": 0.751, "recall@5": 0.923, "recall@20": 0.972, "mrr@10": 0.822},
}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def load_cfg(path: Path) -> dict[str, Any]:
    """YAML over DEFAULTS; unknown keys are rejected so a typo cannot be silently ignored."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def merge(base: dict[str, Any], over: dict[str, Any], where: str) -> dict[str, Any]:
        unknown = set(over) - set(base)
        if unknown:
            raise KeyError(f"unknown {where} keys: {sorted(unknown)}")
        out = dict(base)
        for k, v in over.items():
            out[k] = merge(base[k], v, f"{where}.{k}") if isinstance(base[k], dict) else v
        return out

    return merge(DEFAULTS, raw, "config")


def threshold_stats(z: np.ndarray, impossible: np.ndarray, t: float) -> dict[str, float]:
    """Balanced accuracy of the decide-to-answer rule ``z >= t``."""
    answered = z >= t
    answerable = ~impossible
    tpr = float(answered[answerable].mean()) if answerable.any() else float("nan")
    tnr = float((~answered[impossible]).mean()) if impossible.any() else float("nan")
    return {"threshold": float(t), "coverage": tpr, "unanswerable_abstain": tnr,
            "balanced_accuracy": float(np.nanmean([tpr, tnr]))}


def choose_threshold(z: np.ndarray, impossible: np.ndarray, grid: list[float],
                     min_coverage: float) -> dict[str, float]:
    """Best balanced accuracy on validation among thresholds that keep answerable coverage >= min_coverage.

    The coverage floor is an operating decision made before looking: a gate that refuses a third of
    answerable questions is not useful however well it rejects the rest. Ties go to the lower threshold.
    """
    start, stop, step = grid
    rows = [threshold_stats(z, impossible, float(t)) for t in np.arange(start, stop + step / 2, step)]
    eligible = [r for r in rows if np.nan_to_num(r["coverage"], nan=1.0) >= min_coverage] or rows
    best = eligible[0]
    for r in eligible[1:]:
        if r["balanced_accuracy"] > best["balanced_accuracy"] + 1e-12:
            best = r
    return best


def gate_curve(answerable_z: np.ndarray, out_of_corpus_z: np.ndarray,
               grid: list[float]) -> list[dict[str, float]]:
    """The trade-off the threshold was chosen from: coverage vs out-of-corpus refusal at each threshold."""
    start, stop, step = grid
    rows = []
    for t in np.arange(start, stop + step / 2, step):
        cov = float((answerable_z >= t).mean()) if answerable_z.size else float("nan")
        abs_ = float((out_of_corpus_z < t).mean()) if out_of_corpus_z.size else float("nan")
        rows.append({"threshold": round(float(t), 2), "coverage": round(cov, 4),
                     "out_of_corpus_abstained": round(abs_, 4),
                     "balanced_accuracy": round(float(np.nanmean([cov, abs_])), 4)})
    return rows


def retrieval_table(svc: RagService, questions: list[Any], gold: SupportIndex, ks: list[int]) -> dict[str, Any]:
    """Recall@{k} and MRR@10 for the answerable questions, plus ms/query, timed through ``retrieve``."""
    rows: list[dict[str, float]] = []
    times: list[float] = []
    for q in questions:
        if q.is_impossible:
            continue
        t0 = time.perf_counter()
        ranked = [p.cid for p in svc.retrieve(q.text, max(ks))]
        times.append((time.perf_counter() - t0) * 1000)
        g = gold.gold(q)
        row = {f"recall@{k}": recall_at_k(ranked, g, k) for k in ks}
        row["mrr@10"] = mrr_at_k(ranked, g, 10)
        rows.append(row)
    cols = [c for c in rows[0]] if rows else []
    out: dict[str, Any] = {c: round(float(np.mean([r[c] for r in rows])), 6) for c in cols}
    out["ms_per_query"] = round(float(np.mean(times)), 3) if times else float("nan")
    out["n_questions"] = len(rows)
    return out


def gate_slice(svc: RagService, questions: list[Any]) -> dict[str, Any]:
    """Run every question through ``answer`` and score the answers and the abstention decision."""
    em, f1 = [], []
    answered_answerable, abstained_unanswerable = [], []
    n_answerable = n_unanswerable = 0
    t0 = time.perf_counter()
    for q in questions:
        out = svc.answer(q.text)
        em.append(squad_em(out["answer"] or "", q.answers))
        f1.append(squad_f1(out["answer"] or "", q.answers))
        if q.is_impossible:
            n_unanswerable += 1
            abstained_unanswerable.append(out["abstained"])
        else:
            n_answerable += 1
            answered_answerable.append(not out["abstained"])
    ms = (time.perf_counter() - t0) * 1000 / max(len(questions), 1)
    cov = float(np.mean(answered_answerable)) if n_answerable else float("nan")
    tnr = float(np.mean(abstained_unanswerable)) if n_unanswerable else float("nan")
    return {
        "n_questions": len(questions), "n_answerable": n_answerable, "n_unanswerable": n_unanswerable,
        "em": round(float(np.mean(em)), 6), "f1": round(float(np.mean(f1)), 6),
        "answerable_answered": round(cov, 6), "unanswerable_abstained": round(tnr, 6),
        "balanced_accuracy": round(float(np.nanmean([cov, tnr])), 6),
        "ms_per_question": round(ms, 3),
    }


def reader_slice(svc: RagService, questions: list[Any]) -> dict[str, float]:
    """Reader quality alone: quote a sentence for every answerable question, ignoring the gate.

    ``answer_in_quote`` asks whether the quoted sentence *contains* a gold span. That is the fair
    question for a sentence-level reader, which can never match a 3-4 word span exactly (EM 0.000 by
    construction); EM/F1 are reported anyway so the gap to the fine-tuned reader is explicit.
    """
    em, f1, hit = [], [], []
    for q in questions:
        if q.is_impossible:
            continue
        quoted = svc.reader.read(q.text, svc.retrieve(q.text))
        text = quoted[1] if quoted else ""
        em.append(squad_em(text, q.answers))
        f1.append(squad_f1(text, q.answers))
        hit.append(float(any(contains(text, a) for a in q.answers)))
    return {"em": round(float(np.mean(em)), 6), "f1": round(float(np.mean(f1)), 6),
            "answer_in_quote": round(float(np.mean(hit)), 4), "n_questions": len(em)}


def probe_questions(train_questions: list[Any], n: int, seed: int) -> list[Any]:
    """SQuAD train questions whose answers are not in the dev corpus (the two article sets are disjoint).

    This is the gate's real job: refuse questions the corpus cannot answer. SQuAD 2.0's own
    unanswerables are written against the *same* paragraphs as answerable ones, so lexical retrieval
    cannot separate them (that is what the report measures); these are natural out-of-corpus questions
    instead, from the same distribution and format.
    """
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(train_questions), size=min(n, len(train_questions)), replace=False))
    return [train_questions[i] for i in idx]


def answered_rate(svc: RagService, questions: list[Any]) -> dict[str, float]:
    """Share of questions the service answers, and its EM/F1 (which count abstentions as empty)."""
    out = [svc.answer(q.text) for q in questions]
    return {"n_questions": len(out), "answered": round(float(np.mean([not o["abstained"] for o in out])), 4),
            "em": round(float(np.mean([squad_em(o["answer"] or "", q.answers)
                                       for o, q in zip(out, questions, strict=True)])), 6),
            "f1": round(float(np.mean([squad_f1(o["answer"] or "", q.answers)
                                       for o, q in zip(out, questions, strict=True)])), 6)}



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/serve.yaml", help="serve config (YAML)")
    args = ap.parse_args(argv)
    set_seed(0)
    cfg = load_cfg(Path(args.config))
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    d, r = cfg["data"], cfg["retrieval"]

    log.info("building the dev split (downloads SQuAD 2.0 into %s on first run)", d["raw_dir"])
    ds = build_dataset(DataConfig(raw_dir=d["raw_dir"], n_val_articles=int(d["n_val_articles"]),
                                  n_val_questions=int(d["n_val_questions"]),
                                  n_test_questions=int(d["n_test_questions"]),
                                  n_train_examples=int(d["n_train_examples"]), split_seed=int(d["split_seed"])))
    chunks = make_chunks(ds.dev_articles, r["chunker"], int(r["window_words"]), int(r["window_overlap"]))
    gold = SupportIndex(chunks)
    log.info("%d %s chunks over %d dev articles; val %d questions, test %d",
             len(chunks), r["chunker"], len(ds.dev_articles), len(ds.val_questions), len(ds.test_questions))

    (out / "chunks.json").write_text(json.dumps(
        [{"cid": c.cid, "article": c.article, "start": c.start, "end": c.end, "text": c.text} for c in chunks],
        ensure_ascii=False), encoding="utf-8")
    write_json(ds.summary, out / "data_summary.json")
    config: dict[str, Any] = {
        "chunker": r["chunker"], "window_words": int(r["window_words"]),
        "window_overlap": int(r["window_overlap"]), "n_chunks": len(chunks),
        "method": "bm25", "k_context": int(r["k_context"]), "ks": list(r["ks"]), "pool": POOL,
        "standout_threshold": 0.0,  # replaced below after choosing on validation
        "threshold_choice": {"split": "val", "metric": "balanced_accuracy",
                             "rule": "answer when standout >= threshold"},
    }
    write_json(config, out / "config.json")
    write_json({
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git_sha(), "ragqa": __version__, "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(),
        "dataset": "SQuAD 2.0 dev (CC BY-SA 4.0), 35 articles",
        "artifact": {"chunker": r["chunker"], "n_chunks": len(chunks), "method": "bm25"},
        "served_reader": "sentence-level extractive quote (deterministic baseline)",
    }, out / "metadata.json")

    svc = RagService(out)
    # Gate calibration target: answerable validation questions vs questions whose answers are not in
    # the corpus (SQuAD train, disjoint articles). SQuAD's own unanswerables are a different, harder
    # task and are reported separately rather than used to tune.
    probe = probe_questions(ds.train_questions, 800, seed=1234)
    probe_val, probe_test = probe[:300], probe[300:]
    z_val = np.array([svc.strength(q.text) for q in ds.val_questions])
    imp_val = np.array([q.is_impossible for q in ds.val_questions])
    z_probe = np.array([svc.strength(q.text) for q in probe_val])
    z_all = np.concatenate([z_val[~imp_val], z_probe])
    lab_all = np.concatenate([np.zeros(int((~imp_val).sum()), bool), np.ones(len(z_probe), bool)])
    chosen = choose_threshold(z_all, lab_all, [float(x) for x in cfg["threshold"]["grid"]],
                              float(cfg["threshold"]["min_coverage"]))
    config["standout_threshold"] = chosen["threshold"]
    write_json(config, out / "config.json")
    svc = RagService(out)  # reload so every measurement below sees the threshold the artifact ships
    log.info("threshold %.2f chosen on validation (balanced accuracy %.3f)", chosen["threshold"],
             chosen["balanced_accuracy"])

    ks = [int(k) for k in r["ks"]]
    gate_test = gate_slice(svc, ds.test_questions)
    probe_test_out = answered_rate(svc, probe_test)
    gate_test["out_of_corpus_abstained"] = round(1.0 - probe_test_out["answered"], 4)
    gate_test["balanced_accuracy_out_of_corpus"] = round(
        float(np.mean([gate_test["answerable_answered"], gate_test["out_of_corpus_abstained"]])), 4)
    metrics: dict[str, Any] = {
        "serving": {
            "retrieval": {"val": retrieval_table(svc, ds.val_questions, gold, ks),
                          "test": retrieval_table(svc, ds.test_questions, gold, ks)},
            "gate": {"val": gate_slice(svc, ds.val_questions), "test": gate_test,
                     "val_out_of_corpus": answered_rate(svc, probe_val),
                     "curve": {"val": gate_curve(z_val[~imp_val], z_probe, [1.5, 4.5, 0.5]),
                               "test": gate_curve(np.array([svc.strength(q.text) for q in ds.test_questions
                                                            if not q.is_impossible]),
                                                  np.array([svc.strength(q.text) for q in probe_test]),
                                                  [1.5, 4.5, 0.5])},
                     "chosen": {"threshold": chosen["threshold"],
                                "balanced_accuracy": round(chosen["balanced_accuracy"], 4),
                                "target": "answerable vs out-of-corpus (SQuAD train, disjoint articles)",
                     "min_coverage": float(cfg["threshold"]["min_coverage"])}},
            "reader": {"val": reader_slice(svc, ds.val_questions), "test": reader_slice(svc, ds.test_questions)},
            "probe": {"source": "SQuAD train questions vs the dev corpus (disjoint articles by construction)",
                      "n_val": len(probe_val), "n_test": len(probe_test)},
        },
        "committed": {"retrieval": COMMITTED_RETRIEVAL,
                      "source": "reports/kaggle_t4/squad/retrieval.md (window + bm25, answerable only)"},
        "artifact": {"chunks": len(chunks), "chunker": r["chunker"], "threshold": chosen["threshold"],
                     "bytes": sum(p.stat().st_size for p in out.glob("*.json"))},
    }
    write_json(metrics, out / "metrics.json")

    rt, gate = metrics["serving"]["retrieval"], metrics["serving"]["gate"]
    print(f"\nartifact {out}  ({metrics['artifact']['bytes'] / 1e6:.2f} MB, {len(chunks)} chunks)")
    print(f"threshold {chosen['threshold']:.2f}  (val balanced accuracy {chosen['balanced_accuracy']:.3f}, "
          f"answerable vs out-of-corpus)")
    for split in ("val", "test"):
        row = rt[split]
        print(f"retrieval {split:4s}  recall@1 {row['recall@1']:.3f}  recall@5 {row['recall@5']:.3f}  "
              f"recall@20 {row['recall@20']:.3f}  mrr@10 {row['mrr@10']:.3f}  {row['ms_per_query']:.2f} ms/q  "
              f"n={row['n_questions']}")
    g = gate["test"]
    print(f"gate      test  answered {g['answerable_answered']:.3f} of answerable  "
          f"abstained {g['out_of_corpus_abstained']:.3f} of out-of-corpus  "
          f"abstained {g['unanswerable_abstained']:.3f} of SQuAD-unanswerable  EM {g['em']:.3f}  F1 {g['f1']:.3f}")
    print(f"reader alone (test answerable): EM {metrics['serving']['reader']['test']['em']:.3f}  "
          f"F1 {metrics['serving']['reader']['test']['f1']:.3f}  answer in quote "
          f"{metrics['serving']['reader']['test']['answer_in_quote']:.3f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
