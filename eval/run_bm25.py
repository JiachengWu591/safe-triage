"""BM25 on dev: a small grid on the comparison sample, then the chosen setting on more issues.

    uv run python -m eval.run_bm25 grid
    uv run python -m eval.run_bm25 full --setting t3_b2000_q500

Writes issue numbers and scores only, to data/p2/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.bm25 import BM25, issue_text, tokenize
from eval.dataset import DEV_REPOS, Row, load_corpus, load_rows

OUT = Path("data") / "p2"
KEEP = 20
R_SIZE = 147  # METRICS.md section 1: the smallest number of dev duplicates in a repository
S_SIZE = 1000


@dataclass(frozen=True)
class Setting:
    title_weight: int
    body_chars: int  # indexed
    query_chars: int  # of the body, when searching


SETTINGS: dict[str, Setting] = {
    "t1_b0_q0": Setting(1, 0, 0),
    "t3_b2000_q0": Setting(3, 2000, 0),
    "t3_b2000_q500": Setting(3, 2000, 500),
    "t3_b2000_q2000": Setting(3, 2000, 2000),
    "t1_b2000_q2000": Setting(1, 2000, 2000),
}


def wanted(rows: Iterable[Row], full: bool) -> list[Row]:
    rows = list(rows)
    duplicates = [r for r in rows if r.kind == "duplicate"]
    if not full:
        return duplicates[:R_SIZE]
    return sorted({*rows[:S_SIZE], *duplicates}, key=lambda r: r.rank)


def run(repo: str, name: str, full: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    setting = SETTINGS[name]
    rows = load_rows(repo)
    corpus = load_corpus(repo, max(r.number for r in rows))
    started = time.perf_counter()
    index = BM25.build(
        tokenize(issue_text(t, b, title_weight=setting.title_weight, body_chars=setting.body_chars))
        for t, b in zip(corpus.titles, corpus.bodies, strict=True)
    )
    build_seconds = time.perf_counter() - started
    results = []
    for row in wanted(rows, full):
        at = corpus.position[row.number]
        started = time.perf_counter()
        query = tokenize(
            issue_text(
                corpus.titles[at],
                corpus.bodies[at],
                title_weight=1,
                body_chars=setting.query_chars,
            )
        )
        found = index.search(query, before=at, limit=KEEP)
        results.append(
            {
                "repo": repo,
                "number": row.number,
                "candidates": [corpus.numbers[p] for p, _ in found],
                "scores": [round(s, 3) for _, s in found],
                "seconds": round(time.perf_counter() - started, 4),
            }
        )
    info = {
        "repo": repo,
        "documents": len(corpus.numbers),
        "build_seconds": round(build_seconds, 1),
        "index_bytes": index.size_bytes(),
        "words": len(index.postings),
    }
    return results, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["grid", "full"])
    parser.add_argument("--setting", choices=SETTINGS)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args(argv)
    full = options.what == "full"
    names = [options.setting] if options.setting else list(SETTINGS)
    OUT.mkdir(parents=True, exist_ok=True)
    # The big repositories first, so the pool is not left waiting for one of them.
    jobs = [(repo, name) for repo in reversed(DEV_REPOS) for name in names]
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    infos: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    with ProcessPoolExecutor(options.workers) as pool:
        futures = [(name, pool.submit(run, repo, name, full)) for repo, name in jobs]
        for name, future in futures:
            results, info = future.result()
            collected[name] += results
            infos[name].append(info)
            print(name, info, flush=True)
    for name in names:
        stem = f"bm25_{name}{'_full' if full else ''}"
        text = "".join(json.dumps(r) + "\n" for r in collected[name])
        (OUT / f"{stem}.jsonl").write_bytes(text.encode("utf-8"))
        (OUT / f"{stem}_info.json").write_bytes(json.dumps(infos[name], indent=1).encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
