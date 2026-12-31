"""The label baseline of eval/METRICS.md, section 4: always guess the most common label.

    uv run python -m eval.label_baseline

Reads committed files only.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence

from eval.dataset import DEV_REPOS, Row, load_allowlist, load_rows
from eval.stats import rate

S_SIZE = 1000


def answer(row: Row, allowed: Sequence[str]) -> frozenset[str]:
    return frozenset(row.labels) & frozenset(allowed)


def guess(row: Row, by_frequency: Sequence[str]) -> str | None:
    """The most common label that the issue did not already carry when it was opened."""
    return next((name for name in by_frequency if name not in row.at_creation), None)


def main() -> int:
    print("| repository | issues | with an answer | baseline right | the label it guesses |")
    print("|---|---|---|---|---|")
    pooled = Counter[str]()
    sample = Counter[str]()
    for repo in DEV_REPOS:
        # The lists are ordered by dev frequency; tests/test_eval_basics.py checks that.
        allowed = load_allowlist(repo)
        rows = load_rows(repo)
        for tally, chosen in ((pooled, rows), (sample, rows[:S_SIZE])):
            answered = [(r, answer(r, allowed)) for r in chosen if answer(r, allowed)]
            right = sum(guess(r, allowed) in gold for r, gold in answered)
            tally["issues"] += len(chosen)
            tally["answered"] += len(answered)
            tally["right"] += right
            if chosen is rows:
                guesses = Counter(guess(r, allowed) for r, _ in answered)
                top = ", ".join(f"`{name}` {count}" for name, count in guesses.most_common(2))
                cells = [str(len(rows)), rate(len(answered), len(rows))]
                print(f"| {repo} | {' | '.join(cells)} | {rate(right, len(answered))} | {top} |")
    for name, tally in (("all dev", pooled), (f"S, {S_SIZE} per repository", sample)):
        cells = [str(tally["issues"]), rate(tally["answered"], tally["issues"])]
        print(f"| {name} | {' | '.join(cells)} | {rate(tally['right'], tally['answered'])} | |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
