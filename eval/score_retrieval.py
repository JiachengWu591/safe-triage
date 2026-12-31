"""Score the retrieval methods on dev as eval/METRICS.md defines it.

    uv run python -m eval.score_retrieval collect   # data/p2/ -> eval/rows/p2/
    uv run python -m eval.score_retrieval report    # tables, from committed files only

`collect` copies issue numbers and nothing else, so the committed rows hold no
issue text. `report` needs neither the network nor the local text.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

from eval.dataset import DEV_REPOS, Row, load_corpus, load_rows
from eval.run_bm25 import R_SIZE
from eval.stats import discordant, holm, mcnemar_exact, percentile, rate

RAW = Path("data") / "p2"
ROWS = Path("eval") / "rows" / "p2"
GROUPS_FILE = ROWS / "tool_crash.json"
K = 5

Found = dict[tuple[str, int], list[int]]


def comparison_sample() -> list[Row]:
    """R: the first 147 dev duplicates of every repository."""
    return [
        row
        for repo in DEV_REPOS
        for row in [r for r in load_rows(repo) if r.kind == "duplicate"][:R_SIZE]
    ]


def read_lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def hit(row: Row, candidates: list[int], k: int = K) -> bool:
    return bool(row.answers & set(candidates[:k]))


def collect() -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    keep = ("repo", "number", "seconds", "search_type", "status")
    for path in sorted(RAW.glob("*.jsonl")):
        # The full runs are for the score line, which needs scores but not a long tail.
        depth = 5 if path.stem.endswith("_full") else 20
        rows = []
        for r in read_lines(path):
            row = {k: r[k] for k in keep if k in r} | {"candidates": r["candidates"][:depth]}
            if path.stem.endswith("_full"):
                row["scores"] = r["scores"][:depth]
            rows.append(row)
        rows.sort(key=lambda r: (r["repo"], r["number"]))
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        (ROWS / path.name).write_bytes(text.encode("utf-8"))
        print(path.name, len(rows))
    flutter = load_rows("flutter/flutter")
    corpus = load_corpus("flutter/flutter", max(r.number for r in flutter))
    numbers = sorted(r.number for r in flutter if corpus.is_tool_crash(r.number))
    text = json.dumps({"flutter/flutter": numbers}) + "\n"
    GROUPS_FILE.write_bytes(text.encode("utf-8"))


def tool_crash_numbers() -> set[int]:
    return set(json.loads(GROUPS_FILE.read_text(encoding="utf-8"))["flutter/flutter"])


def load_found(path: Path) -> Found:
    return {(r["repo"], r["number"]): r["candidates"] for r in read_lines(path)}


def report(only: list[str]) -> None:
    sample = comparison_sample()
    tool_crash = tool_crash_numbers()
    paths = [p for p in sorted(ROWS.glob("*.jsonl")) if not p.stem.endswith("_full")]
    unanswered = {p.stem: sum(r.get("status", 200) != 200 for r in read_lines(p)) for p in paths}
    print("queries GitHub did not answer:", {k: v for k, v in unanswered.items() if v} or "none")
    methods = {p.stem: load_found(p) for p in paths if not only or p.stem in only}
    complete = {
        name: found
        for name, found in methods.items()
        if all((r.repo, r.number) in found for r in sample)
    }
    for name in methods.keys() - complete.keys():
        print(f"(incomplete, skipped: {name})")

    print(f"\nRecall@{K} on R, {len(sample)} dev duplicates, {R_SIZE} per repository\n")
    header = [r.split("/")[1] for r in DEV_REPOS]
    print("| method | " + " | ".join(header) + " | all | flutter without tool_crash |")
    print("|---" * (len(header) + 3) + "|")
    verdicts: dict[str, list[bool]] = {}
    for name, found in complete.items():
        hits = [hit(r, found[r.repo, r.number]) for r in sample]
        verdicts[name] = hits
        cells = []
        for repo in DEV_REPOS:
            own = [h for h, r in zip(hits, sample, strict=True) if r.repo == repo]
            cells.append(rate(sum(own), len(own)))
        plain = [
            h
            for h, r in zip(hits, sample, strict=True)
            if r.repo == "flutter/flutter" and r.number not in tool_crash
        ]
        cells += [rate(sum(hits), len(hits)), rate(sum(plain), len(plain))]
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\n| method | R@1 | R@3 | R@5 | R@20 | seconds, median | seconds, p95 |")
    print("|---|---|---|---|---|---|---|")
    for name, found in complete.items():
        shares = [
            sum(hit(r, found[r.repo, r.number], k) for r in sample) / len(sample)
            for k in (1, 3, 5, 20)
        ]
        times = [r["seconds"] for r in read_lines(ROWS / f"{name}.jsonl") if r.get("seconds")]
        clock = [f"{percentile(times, q):.2f}" for q in (0.5, 0.95)] if times else ["", ""]
        print(f"| {name} | " + " | ".join([f"{s:.1%}" for s in shares] + clock) + " |")

    pairs = list(combinations(verdicts, 2))
    counts = [discordant(verdicts[a], verdicts[b]) for a, b in pairs]
    adjusted = holm([mcnemar_exact(*c) for c in counts])
    print("\n| a | b | only a | only b | difference (points) | p, Holm | told apart |")
    print("|---|---|---|---|---|---|---|")
    for (a, b), (only_a, only_b), p in zip(pairs, counts, adjusted, strict=True):
        points = 100 * (only_a - only_b) / len(sample)
        apart = p < 0.05 and abs(points) >= 5
        print(f"| {a} | {b} | {only_a} | {only_b} | {points:+.1f} | {p:.2g} | {apart} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["collect", "report"])
    parser.add_argument("--only", nargs="*", default=[])
    options = parser.parse_args(argv)
    if options.what == "collect":
        collect()
    else:
        report(options.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
