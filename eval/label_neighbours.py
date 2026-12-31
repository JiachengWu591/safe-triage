"""How accurate a label guess can be at a given coverage, without a language model.

    uv run --with numpy==2.6.0 python -m eval.label_neighbours

A reference for setting thresholds, not a proposed method: guess the label that
the most similar earlier issues got, and speak only when they agree enough. It
needs the vectors that eval.embed leaves in data/p2/, and looks at dev only.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from eval.dataset import DEV_REPOS, load_allowlist, load_corpus, load_rows
from eval.label_baseline import answer
from eval.run_bm25 import OUT
from eval.stats import rate

S_SIZE = 1000
NEIGHBOURS = 15

# repo, agreement of the neighbours, right or wrong (None when there is no answer)
Guess = tuple[str, float, bool | None]


def guesses(repo: str) -> list[Guess]:
    rows = load_rows(repo)
    allowed = load_allowlist(repo)
    corpus = load_corpus(repo, max(r.number for r in rows))
    matrix = np.load(OUT / "vectors" / f"{repo.replace('/', '__')}_int8.npy")
    known = sorted((r for r in rows if answer(r, allowed)), key=lambda r: r.number)
    positions = np.array([corpus.position[r.number] for r in known])
    result: list[Guess] = []
    for row in rows[:S_SIZE]:
        at = corpus.position[row.number]
        earlier = int(np.searchsorted(positions, at))
        votes: Counter[str] = Counter()
        if earlier:
            scores = matrix[positions[:earlier]] @ matrix[at]
            for i in np.argsort(-scores, kind="stable")[:NEIGHBOURS]:
                votes.update(answer(known[int(i)], allowed) - set(row.at_creation))
        gold = answer(row, allowed)
        if votes:
            name, count = max(votes.items(), key=lambda v: (v[1], v[0]))
            result.append((repo, count / NEIGHBOURS, name in gold if gold else None))
        else:
            result.append((repo, 0.0, False if gold else None))
    return result


def main() -> int:
    everything = [g for repo in DEV_REPOS for g in guesses(repo)]
    print("| coverage aimed at | all | " + " | ".join(DEV_REPOS) + " |")
    print("|---" * (len(DEV_REPOS) + 2) + "|")
    for target in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        cells = []
        for repo in ("all", *DEV_REPOS):
            own = [g for g in everything if repo in (g[0], "all")]
            # Each column speaks on its own most agreed-on share of the issues.
            chosen = sorted(own, key=lambda g: -g[1])[: round(target * len(own))]
            judged = [g[2] for g in chosen if g[2] is not None]
            cells.append(rate(sum(judged), len(judged)))
        print(f"| {target:.0%} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
