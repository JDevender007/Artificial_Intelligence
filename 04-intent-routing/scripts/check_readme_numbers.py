"""Check that the README's tables are copied from the committed report, cell for cell.

The README is a summary of ``reports/kaggle_t4/`` and is the file people actually read, so it is the one
that drifts silently. This script parses the markdown tables in both places and compares numbers, not
prose: every cell of the README's results table and every Kaggle latency row must equal the corresponding
cell of the report it claims to come from.

Latency cells are compared as numbers with a half-unit tolerance, because the README rounds milliseconds
to two decimals; the laptop rows are skipped, since they come from ``reports/baselines_local/`` (a run that
must stay untouched) and are checked by that directory instead. Nothing here is re-computed: it proves the
README agrees with the report, not that the report is right.

Usage:
    python scripts/check_readme_numbers.py

Exits 0 when every cell matches, 1 otherwise, listing the mismatches.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPORTS = ROOT / "reports" / "kaggle_t4"

# README label -> report label
RESULT_NAMES = {
    "majority": "majority",
    "tfidf_lr (C=20)": "tfidf_lr",
    "distilbert (control)": "distilbert",
    "distilbert_cw": "distilbert_cw",
}
# README device label -> report device label
DEVICES = {"cpu": "cpu", "T4": "cuda"}
TOL = 0.006  # the README prints milliseconds with two decimals, the report with three


def normalise(text: str) -> str:
    """Typographic minus/space and bold markers compare equal to plain ASCII."""
    return (text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
            .replace("**", "").replace("*", "")).strip()


def tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every markdown table: (header cells, body rows), separator rows dropped."""
    out: list[tuple[list[str], list[list[str]]]] = []
    header: list[str] | None = None
    body: list[list[str]] = []
    for line in text.splitlines():
        cells = [normalise(c) for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else []
        if cells and all(set(c) <= set("-: ") and c for c in cells):
            continue  # the |---|---| separator
        if cells and header is None:
            header, body = cells, []
        elif cells and header is not None:
            body.append(cells)
        elif header is not None:
            out.append((header, body))
            header, body = None, []
    if header is not None:
        out.append((header, body))
    return out


def find(text: str, first: str, second: str = "") -> tuple[list[str], list[list[str]]] | None:
    """The first table whose header starts with ``first`` (and whose second column starts with ``second``)."""
    for header, body in tables(text):
        if header and header[0] == first and (not second or (len(header) > 1 and header[1].startswith(second))):
            return header, body
    return None


def num(cell: str) -> float:
    """A cell as a number, tolerating thousands separators."""
    return float(cell.replace(",", ""))


def main() -> int:
    readme = README.read_text(encoding="utf-8")
    problems: list[str] = []
    checked = 0

    # 1. results: rows matched by explicit name mapping, all four numeric columns compared verbatim
    rep = find((REPORTS / "results.md").read_text(encoding="utf-8"), "model", "macro")
    got = find(readme, "model", "macro")
    if rep is None or got is None:
        problems.append("results table not found")
    else:
        report_by_name = {normalise(r[0]): r for r in rep[1]}
        seen: set[str] = set()
        if len(got[1]) != len(rep[1]):
            problems.append(f"results: README has {len(got[1])} rows, report has {len(rep[1])}")
        for row in got[1]:
            key = RESULT_NAMES.get(row[0])
            if key is None:
                problems.append(f"results: unmapped README model {row[0]!r}")
                continue
            if key not in report_by_name:
                problems.append(f"results: {key!r} is not a row of the report")
                continue
            seen.add(key)
            want = report_by_name[key]
            for c in range(1, len(want)):
                checked += 1
                if row[c] != want[c]:
                    problems.append(f"results {key} col {c}: README {row[c]!r} != report {want[c]!r}")
        missing = set(report_by_name) - seen
        if missing:
            problems.append(f"results: README is missing rows {sorted(missing)}")

    # 2. latency: only the Kaggle rows; numbers, not strings, because the README rounds
    rep_l = find((REPORTS / "latency.md").read_text(encoding="utf-8"), "model", "device")
    got_l = find(readme, "model", "machine")
    if rep_l is None or got_l is None:
        problems.append("latency table not found")
    else:
        index = {(r[0], r[1], r[2]): r for r in rep_l[1]}
        checked_rows = 0
        for row in got_l[1]:
            if row[1] != "Kaggle":
                continue  # the laptop rows come from reports/baselines_local/
            device = DEVICES.get(row[2])
            if device is None:
                problems.append(f"latency: unmapped README device {row[2]!r}")
                continue
            key = (RESULT_NAMES.get(row[0], row[0]), device, row[3])
            want = index.get(key)
            if want is None:
                problems.append(f"latency: no report row for {key}")
                continue
            checked_rows += 1
            for readme_c, rep_c, name in ((4, 3, "ms/text"), (5, 5, "batch p95 ms")):
                checked += 1
                if abs(num(row[readme_c]) - num(want[rep_c])) > TOL:
                    problems.append(f"latency {key} {name}: README {row[readme_c]!r} != report {want[rep_c]!r}")
            checked += 1
            if int(num(row[6])) != int(num(want[6])):
                problems.append(f"latency {key} texts/s: README {row[6]!r} != report {want[6]!r}")
        if checked_rows == 0:
            problems.append("latency: no Kaggle rows found in the README")

    if problems:
        print(f"FAIL - {len(problems)} problem(s) in README tables:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OK - {checked} table cells in README.md match reports/kaggle_t4/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
