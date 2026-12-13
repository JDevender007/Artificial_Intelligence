"""Check that docs/ACCURACY.md agrees with the committed report files.

The accuracy page is a hand-maintained summary of eleven separate reports, which
is exactly the kind of document that silently drifts. This script checks it four
ways:

1. every ``mean ± std`` pair in the summary table must appear in that project's
   report file;
2. every ``mean ± std`` pair anywhere else in the prose must appear in *some*
   report or in ``docs/ACCURACY_SWEEP.md``, so a typo cannot hide in a sentence;
3. the ``SPOT`` figures — scores quoted bare, which a pair check would miss — must
   still exist in that project's report (that is a check on the report, not on the
   sentence: a bare ``0.302`` in prose is not verified against anything);
4. the "Sweep deltas" table must agree with ``docs/ACCURACY_SWEEP.md``, which
   holds the pre-sweep numbers that the reports no longer contain.

It is a text-level check, not a re-computation: it proves the page agrees with
the reports, not that the reports are correct.

Usage:
    python scripts/check_accuracy_doc.py

Exits 0 when everything matches, 1 otherwise, listing every mismatch.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "ACCURACY.md"
SWEEP = ROOT / "docs" / "ACCURACY_SWEEP.md"

# project number -> report files that may legitimately contain its numbers
REPORTS: dict[str, tuple[str, ...]] = {
    "01": ("01-credit-risk-scoring/reports/results.md",),
    "02": ("02-vision-from-scratch/reports/kaggle_t4/results.md",),
    "03": ("03-ppe-safety-vision/reports/kaggle_t4/results.md",),
    "04": ("04-intent-routing/reports/kaggle_t4/results.md",
           "04-intent-routing/reports/kaggle_t4/ensemble.md",
           "04-intent-routing/reports/split43/results.md",
           "04-intent-routing/reports/split43/ensemble.md"),
    "05": ("05-load-forecasting/reports/kaggle_cpu/results.md",),
    "06": ("06-two-tower-recsys/reports/kaggle_t4/results.md",),
    "07": ("07-openbook-qa/reports/kaggle_t4/squad/results.md",),
    "08": ("08-guarded-tool-agent/reports/kaggle_t4/eval/results.md",),
    "09": ("09-domain-lora/reports/kaggle_t4/main/results.md",),
    "10": ("10-rl-inventory-control/reports/kaggle_cpu/results.md",),
    "11": ("11-credit-risk-mlops/reports/results.md",),
}

# figures quoted without a ± that a pair check would therefore miss, and that
# must be present in the *current* report for that project
SPOT: dict[str, tuple[str, ...]] = {
    "02": ("0.3266", "0.8502"),
    "04": ("0.9358", "0.9233", "0.0060"),  # the second-draw corroboration, reports/split43/
    "06": ("0.132", "0.361"),
    "07": ("0.302", "0.257"),
    "09": ("25.684", "0.542"),
    "10": ("2,331.1", "-47.7"),
}

# pre-sweep figures: the reports they came from were archived, so the record is
# docs/ACCURACY_SWEEP.md
DELTA_SPOT: dict[str, tuple[str, ...]] = {
    "02": ("0.9535",),
    "07": ("0.719",),
    "09": ("57.8", "19.9", "0.432", "33.29", "33.03"),
}

# thousands separators are used for the reward numbers in P10 (2,326.2 ± 5.2)
PAIR = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*±\s*(\d[\d,]*(?:\.\d+)?)")


def normalise(text: str) -> str:
    """Make typographic minus and 4-space indentation comparable to plain ASCII."""
    return text.replace("\u2212", "-").replace("\u00a0", " ")


def section(text: str, heading: str) -> str:
    """Return the body of a ``##`` section, or exit if it is missing."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    except StopIteration:
        raise SystemExit(f"docs/ACCURACY.md has no {heading!r} section")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def summary_rows(text: str) -> list[tuple[str, str]]:
    """Return ``(project, row_text)`` for the rows of the summary table only."""
    rows: list[tuple[str, str]] = []
    for line in section(text, "## Summary").splitlines():
        if not line.startswith("| "):
            continue
        first = line.split("|")[1].strip()
        if first in REPORTS:
            rows.append((first, line))
    return rows


def delta_rows(text: str) -> list[tuple[str, str]]:
    """Return ``(project, row_text)`` for the rows of the sweep-delta table."""
    rows: list[tuple[str, str]] = []
    for line in section(text, "## Sweep deltas").splitlines():
        if not line.startswith("| "):
            continue
        first = line.split("|")[1].strip()
        if first in REPORTS:
            rows.append((first, line))
    return rows


def report_text(paths: tuple[str, ...]) -> str:
    """Concatenate the given reports after normalisation."""
    parts: list[str] = []
    for rel in paths:
        path = ROOT / rel
        if not path.exists():
            raise SystemExit(f"missing report file: {rel}")
        parts.append(normalise(path.read_text(encoding="utf-8")))
    return "\n".join(parts)


def has_figure(text: str, value: str) -> bool:
    """True when ``value`` occurs as a whole number, not as part of a longer one."""
    return re.search(rf"(?<![\d.,]){re.escape(value)}(?![\d])", text) is not None


def main() -> int:
    doc = normalise(DOC.read_text(encoding="utf-8"))
    rows = summary_rows(doc)
    seen = {project for project, _ in rows}
    problems: list[str] = []

    if seen != set(REPORTS):
        missing = sorted(set(REPORTS) - seen)
        extra = sorted(seen - set(REPORTS))
        problems.append(f"summary table project set wrong (missing={missing}, unexpected={extra})")

    checked_pairs = 0
    checked_spots = 0
    for project, row in rows:
        text = report_text(REPORTS[project])
        pairs = set(PAIR.findall(text))
        for mean, std in PAIR.findall(row):
            checked_pairs += 1
            if (mean, std) not in pairs:
                problems.append(f"P{project}: {mean} ± {std} not found in {REPORTS[project][0]}")

    for project, values in SPOT.items():
        text = report_text(REPORTS[project])
        for value in values:
            checked_spots += 1
            if not has_figure(text, value):
                problems.append(f"P{project}: figure {value} not found in {REPORTS[project][0]}")

    sweep = normalise(SWEEP.read_text(encoding="utf-8"))

    # Every ``mean ± std`` pair anywhere in the prose must come from somewhere real. The table loop above ties
    # each row to its own project; this catches a pair that belongs to no report at all (a typo, or a number
    # invented in the text). Pre-sweep figures legitimately come from the sweep log instead, so it is a source.
    every_source = "\n".join(report_text(REPORTS[p]) for p in REPORTS) + "\n" + sweep
    for mean, std in sorted(set(PAIR.findall(doc)) - set(PAIR.findall(every_source))):
        checked_pairs += 1
        problems.append(f"{mean} ± {std} appears in no report and not in docs/ACCURACY_SWEEP.md")

    sweep_pairs = set(PAIR.findall(sweep))
    for project, row in delta_rows(doc):
        for mean, std in PAIR.findall(row):
            checked_pairs += 1
            if (mean, std) not in sweep_pairs and (mean, std) not in set(
                PAIR.findall(report_text(REPORTS[project]))
            ):
                problems.append(f"P{project} sweep delta: {mean} ± {std} in neither the sweep log nor the report")

    for project, values in DELTA_SPOT.items():
        for value in values:
            checked_spots += 1
            if not has_figure(sweep, value):
                problems.append(f"P{project} sweep delta: pre-sweep figure {value} not in docs/ACCURACY_SWEEP.md")

    if problems:
        print(f"FAIL — {len(problems)} problem(s) in docs/ACCURACY.md:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(
        f"OK — {checked_pairs} mean±std pairs and {checked_spots} single figures "
        f"across {len(rows)} projects all match their reports"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
