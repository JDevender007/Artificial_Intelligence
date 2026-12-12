"""Check that the README's tables are copied from the committed report, cell for cell.

The README is a summary of ``reports/kaggle_t4/`` and is the file people actually read, so it is the one
that drifts silently. This script parses the markdown tables in both places and compares numbers, not
prose: every metric cell in the README's results, segment, bootstrap, index and error-analysis tables must
equal the corresponding cell of the report it claims to come from.

Labels may differ (the README says "two_tower, no logQ" where the report says "two_tower_nologq"), so the
comparison is positional for the segment/index/error tables and by explicit name mapping for the results and
bootstrap tables. Nothing here is re-computed: it proves the README agrees with the report, not that the
report is right.

Usage:
    python scripts/check_readme_numbers.py

Exits 0 when every cell matches, 1 otherwise, listing the mismatches.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPORTS = ROOT / "reports" / "kaggle_t4"

# README label -> report label
RESULT_NAMES = {
    "popularity": "popularity",
    "bpr_mf": "bpr_mf",
    "two_tower": "two_tower",
    "two_tower_pp": "two_tower_pp",
    "two_tower_shared": "two_tower_shared",
    "two_tower, no features": "two_tower_nofeat",
    "two_tower, no logQ": "two_tower_nologq",
    "two_tower, in-batch negs only": "two_tower_inbatch",
}
BOOT_NAMES = {"no features": "two_tower_nofeat", "no logQ": "two_tower_nologq", "in-batch only": "two_tower_inbatch"}
NUM_COLS_RESULTS = 7  # recall@10/20/50, NDCG@10/20, coverage@20, tail share@20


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


def strip_counts(cell: str) -> str:
    return re.sub(r"\s*\(\d[\d,]*\)$", "", cell).strip()


def diff_mapped(name: str, readme_rows: list[list[str]], report_rows: list[list[str]],
                 mapping: list[tuple[int, int]], problems: list[str]) -> int:
    """Compare two tables row by row over an explicit list of (README column, report column)."""
    checked = 0
    if len(readme_rows) != len(report_rows):
        problems.append(f"{name}: README has {len(readme_rows)} rows, report has {len(report_rows)}")
    for i, (mine, theirs) in enumerate(zip(readme_rows, report_rows, strict=False)):
        for mine_c, rep_c in mapping:
            checked += 1
            if mine_c >= len(mine) or rep_c >= len(theirs):
                problems.append(f"{name} row {i + 1}: malformed row (README {len(mine)} cells, report {len(theirs)})")
                continue
            if mine[mine_c] != theirs[rep_c]:
                problems.append(f"{name} row {i + 1} ({mine[0]!r}): README {mine[mine_c]!r} != report {theirs[rep_c]!r}")
    return checked


def main() -> int:
    readme = README.read_text(encoding="utf-8")
    problems: list[str] = []
    checked = 0

    # 1. results
    rep = find((REPORTS / "results.md").read_text(encoding="utf-8"), "model", "recall@10")
    got = find(readme, "model", "recall@10")
    if rep is None or got is None:
        problems.append("results table not found")
    else:
        report_by_name = {normalise(r[0]): r for r in rep[1]}
        seen = set()
        for row in got[1]:
            key = RESULT_NAMES.get(row[0])
            if key is None:
                problems.append(f"results: unmapped README model {row[0]!r}")
                continue
            seen.add(key)
            want = report_by_name[key]
            for c in range(1, NUM_COLS_RESULTS + 1):
                checked += 1
                if row[c] != want[c]:
                    problems.append(f"results {key} col {c}: README {row[c]!r} != report {want[c]!r}")
        missing = set(report_by_name) - seen
        if missing:
            problems.append(f"results: README is missing rows {sorted(missing)}")

    # 2. bootstrap, compared as sets of (A, B, diff, CI)
    rep_b = find((REPORTS / "bootstrap.md").read_text(encoding="utf-8"), "A")
    got_b = find(readme, "A")
    if rep_b is None or got_b is None:
        problems.append("bootstrap table not found")
    else:
        def key(row: list[str]) -> tuple[str, ...]:
            a, b = row[0], BOOT_NAMES.get(row[1], row[1])
            return (a, b, row[2], row[3])

        want = {key(r) for r in rep_b[1]}
        mine = {key(r) for r in got_b[1]}
        checked += 4 * len(want)
        for row in sorted(want - mine):
            problems.append(f"bootstrap: report row missing from README {row}")
        for row in sorted(mine - want):
            problems.append(f"bootstrap: README row not in the report {row}")

    # 3. segments: the README shows a subset of the models, so map columns by name
    seg_rep = find((REPORTS / "segments.md").read_text(encoding="utf-8"), "segment")
    seg_got = find(readme, "segment")
    if seg_rep is None or seg_got is None:
        problems.append("segments table not found")
    else:
        rep_col = {h: i for i, h in enumerate(seg_rep[0])}
        mapping, unmapped = [], []
        for i, h in enumerate(seg_got[0]):
            if i == 0:
                continue
            key = RESULT_NAMES.get(h, h)
            if key in rep_col:
                mapping.append((i, rep_col[key]))
            else:
                unmapped.append(h)
        if unmapped:
            problems.append(f"segments: README columns {unmapped} are not in the report")
        checked += diff_mapped("segments", [[c for c in r] for r in seg_got[1]],
                               [[c for c in r] for r in seg_rep[1]], mapping, problems)

    # 4. index and error analysis: same rows in the same order, numbers positional
    for name, report_file, first in (("index", "index.md", "index"), ("error analysis", "error_analysis.md", "model")):
        second = "head" if first == "model" else ""
        rep_t = find((REPORTS / report_file).read_text(encoding="utf-8"), first, second)
        got_t = find(readme, first, second)
        if rep_t is None or got_t is None:
            problems.append(f"{name} table not found")
            continue
        report_rows = [[strip_counts(c) for c in r] for r in rep_t[1]]
        readme_rows = [[strip_counts(c) for c in r] for r in got_t[1]]
        cols = min(len(rep_t[0]), len(got_t[0]))
        if len(rep_t[0]) != len(got_t[0]):
            problems.append(f"{name}: README has {len(got_t[0])} columns, report has {len(rep_t[0])}")
        checked += diff_mapped(name, readme_rows, report_rows, [(i, i) for i in range(1, cols)], problems)

    if problems:
        print(f"FAIL - {len(problems)} problem(s) in README tables:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OK - {checked} table cells in README.md match reports/kaggle_t4/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
