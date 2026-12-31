"""Do two retrieval methods find more together? An exploration outside the four planned methods.

    uv run python -m eval.fusion

The idea came up after the first 376 hybrid results had been looked at, so the
result is reported separately for the issues looked at before and after the
rule was fixed. The rule: reciprocal rank fusion, k = 60, the first 20 of each
method, equal weights. Reads committed files only.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Sequence

from eval.dataset import DEV_REPOS, Row
from eval.score_retrieval import ROWS, comparison_sample, hit, load_found
from eval.stats import discordant, mcnemar_exact, rate

RRF_K = 60
DEPTH = 20
# The search ran in turn over the repositories, rank by rank; 376 = 75 of each and one more.
SEEN_BEFORE_THE_RULE = 376

BM25 = "bm25_t3_b2000_q2000"
E5 = "e5small_int8"
HYBRID = "github_hybrid_title"


def fuse(lists: Sequence[Sequence[int]]) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for candidates in lists:
        for place, number in enumerate(candidates[:DEPTH], 1):
            scores[number] += 1 / (RRF_K + place)
    return sorted(scores, key=lambda n: (-scores[n], -n))


def in_search_order(sample: Sequence[Row]) -> list[Row]:
    by_repo = {repo: [r for r in sample if r.repo == repo] for repo in DEV_REPOS}
    return [row for group in zip(*by_repo.values(), strict=True) for row in group]


def main() -> int:
    found = {name: load_found(ROWS / f"{name}.jsonl") for name in (BM25, E5, HYBRID)}
    ordered = in_search_order(comparison_sample())
    mixes = {
        "BM25": (BM25,),
        "BM25 + hybrid": (BM25, HYBRID),
        "BM25 + e5": (BM25, E5),
        "all three": (BM25, E5, HYBRID),
    }
    parts = {
        "seen before the rule was fixed": ordered[:SEEN_BEFORE_THE_RULE],
        "not seen before": ordered[SEEN_BEFORE_THE_RULE:],
        "all of R": ordered,
    }
    for title, rows in parts.items():
        print(f"\n{title}, {len(rows)} duplicates\n")
        print("| | R@3 | R@5 | R@10 | against BM25: only this, only BM25, p |")
        print("|---|---|---|---|---|")
        verdicts: dict[str, list[bool]] = {}
        for name, members in mixes.items():
            lists = [fuse([found[m][r.repo, r.number] for m in members]) for r in rows]
            verdicts[name] = [hit(r, c) for r, c in zip(rows, lists, strict=True)]
            shares = [
                rate(sum(hit(r, c, k) for r, c in zip(rows, lists, strict=True)), len(rows))
                for k in (3, 5, 10)
            ]
            more, less = discordant(verdicts[name], verdicts["BM25"])
            versus = "" if name == "BM25" else f"{more}, {less}, {mcnemar_exact(more, less):.2g}"
            print(f"| {name} | " + " | ".join(shares) + f" | {versus} |")
    print("\nBM25 + hybrid by repository, all of R\n")
    for repo in DEV_REPOS:
        own = [r for r in ordered if r.repo == repo]
        lists = [fuse([found[m][repo, r.number] for m in (BM25, HYBRID)]) for r in own]
        print(repo, rate(sum(hit(r, c) for r, c in zip(own, lists, strict=True)), len(own)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
