"""What a prebuilt BM25 index would cost the read job: file size, load time, one query.

    uv run python -m eval.index_cost

The file is plain arrays and a word list, not a pickle: a file that comes from
a cache must not be able to run code when it is loaded.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import tempfile
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from eval.bm25 import BM25, issue_text, tokenize
from eval.dataset import DEV_REPOS, load_corpus, load_rows


def save(index: BM25, path: Path) -> None:
    words = list(index.postings)
    sizes = array("I", (len(index.postings[w]) for w in words))
    with gzip.open(path, "wb", compresslevel=6) as handle:
        header = {"words": words, "documents": len(index.lengths)}
        text = json.dumps(header).encode("utf-8")
        handle.write(len(text).to_bytes(8, "little") + text + sizes.tobytes())
        for word in words:
            handle.write(index.postings[word].tobytes())
        for word in words:
            handle.write(index.counts[word].tobytes())
        handle.write(index.lengths.tobytes())


def load(path: Path) -> BM25:
    with gzip.open(path, "rb") as handle:
        data = io.BytesIO(handle.read())
    header = json.loads(data.read(int.from_bytes(data.read(8), "little")))

    def take(code: str, count: int) -> array[int]:
        values: array[int] = array(code)
        values.frombytes(data.read(count * values.itemsize))
        return values

    words = header["words"]
    sizes = take("I", len(words))
    index = BM25()
    index.postings = {w: take("I", n) for w, n in zip(words, sizes, strict=True)}
    index.counts = {w: take("H", n) for w, n in zip(words, sizes, strict=True)}
    index.lengths = take("I", header["documents"])
    for length in index.lengths:
        index.total_before.append(index.total_before[-1] + length)
    return index


def measure(repo: str) -> dict[str, Any]:
    rows = load_rows(repo)
    corpus = load_corpus(repo, max(r.number for r in rows))
    pairs = list(zip(corpus.titles, corpus.bodies, strict=True))
    started = time.perf_counter()
    index = BM25.build(
        tokenize(issue_text(t, b, title_weight=3, body_chars=2000)) for t, b in pairs
    )
    built = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "index.gz"
        save(index, path)
        size = path.stat().st_size
        saved = time.perf_counter()
        again = load(path)
        loaded = time.perf_counter()
    same = True
    for row in rows[:50]:
        at = corpus.position[row.number]
        query = tokenize(issue_text(*pairs[at], title_weight=1, body_chars=2000))
        same &= again.search(query, before=at) == index.search(query, before=at)
    return {
        "repo": repo,
        "issues": len(pairs),
        "build_seconds": round(built - started, 1),
        "save_seconds": round(saved - built, 1),
        "file_mb": round(size / 1e6, 1),
        "load_seconds": round(loaded - saved, 2),
        "same_results_after_loading": same,
    }


def main() -> int:
    with ProcessPoolExecutor(3) as pool:
        for info in pool.map(measure, DEV_REPOS):
            print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
