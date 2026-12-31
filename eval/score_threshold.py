"""The no-model reference of eval/METRICS.md, section 3: point when the score is high enough.

    uv run python -m eval.score_threshold bm25_t3_b2000_q2000_full e5small_int8_full

Reads committed files only. The line is chosen on the same dev issues it is
reported on, so the numbers are slightly optimistic; it is one parameter.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from eval.dataset import DEV_REPOS, Row, load_rows
from eval.score_retrieval import ROWS, read_lines, tool_crash_numbers
from eval.stats import rate

S_SIZE = 1000
MAX_POINTED = 3
MAX_FALSE_ALARMS = 0.02

Scored = dict[tuple[str, int], list[tuple[int, float]]]


def load_scored(name: str) -> Scored:
    return {
        (r["repo"], r["number"]): list(zip(r["candidates"], r["scores"], strict=False))
        for r in read_lines(ROWS / f"{name}.jsonl")
    }


def pointed(found: list[tuple[int, float]], line: float) -> list[int]:
    return [number for number, score in found[:MAX_POINTED] if score >= line]


def loosest_line(sample: Sequence[Row], scored: Scored) -> float:
    """The lowest line that keeps false alarms on `not_duplicate` issues within the limit."""
    tops = sorted(
        (
            scored[r.repo, r.number][0][1]
            for r in sample
            if r.kind == "not_duplicate" and scored[r.repo, r.number]
        ),
        reverse=True,
    )
    total = sum(r.kind == "not_duplicate" for r in sample)
    allowed = int(MAX_FALSE_ALARMS * total)
    if allowed >= len(tops):
        return 0.0
    # Everything at or above the line is pointed at, so the line sits just above the first
    # score that would be one too many.
    over = tops[allowed]
    return min((s for s in tops[:allowed] if s > over), default=over + 1e-6)


def precision_counts(sample: Sequence[Row], scored: Scored, line: float) -> tuple[int, int]:
    """METRICS.md, section 3, third row: right ones, and everything that counts."""
    right = total = 0
    for row in sample:
        numbers = pointed(scored[row.repo, row.number], line)
        if not numbers:
            continue
        good = bool(row.answers & set(numbers))
        if row.kind == "duplicate":
            right += good
            total += 1
        elif row.kind == "not_duplicate" or (row.kind == "canonical_with_earlier" and not good):
            total += 1
    return right, total


def is_special(row: Row, tool_crash: set[int]) -> bool:
    return row.device_lab or (row.repo == "flutter/flutter" and row.number in tool_crash)


def main(argv: list[str] | None = None) -> int:
    for name in argv if argv is not None else sys.argv[1:]:
        scored = load_scored(name)
        by_repo = {repo: load_rows(repo) for repo in DEV_REPOS}
        sample = [r for rows in by_repo.values() for r in rows[:S_SIZE]]
        everything = [r for rows in by_repo.values() for r in rows if r.kind == "duplicate"]
        line = loosest_line(sample, scored)
        print(f"\n{name}, line {line:.4f}\n")
        columns = ["false alarms (S)", "pointed ones that are real (S)", "found (D)", "R@5 (D)"]
        print("| | " + " | ".join(columns) + " |")
        print("|---|---|---|---|---|")
        special = tool_crash_numbers()
        for label in (*DEV_REPOS, "all", "flutter without tool_crash and device_lab"):
            if label.startswith("flutter without"):
                own = "flutter/flutter"
                s = [r for r in sample if r.repo == own and not is_special(r, special)]
                d = [r for r in everything if r.repo == own and not is_special(r, special)]
            else:
                s = [r for r in sample if label in (r.repo, "all")]
                d = [r for r in everything if label in (r.repo, "all")]
            negatives = [r for r in s if r.kind == "not_duplicate"]
            alarms = sum(bool(pointed(scored[r.repo, r.number], line)) for r in negatives)
            found = sum(bool(r.answers & set(pointed(scored[r.repo, r.number], line))) for r in d)
            top5 = sum(bool(r.answers & {n for n, _ in scored[r.repo, r.number][:5]}) for r in d)
            cells = [
                rate(alarms, len(negatives)),
                rate(*precision_counts(s, scored, line)),
                rate(found, len(d)),
                rate(top5, len(d)),
            ]
            print(f"| {label} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
