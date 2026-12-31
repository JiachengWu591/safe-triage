"""Run GitHub's own issue search as a retrieval baseline. Read-only.

    uv run python -m eval.github_search --method lexical_or --per-repo 147

Searches through the locally logged-in `gh`; the token is never seen here.
Results hold issue numbers only and go to data/p2/, one line per query, so an
interrupted run continues where it stopped.

Unlike the other methods this one searches the live index: it sees today's
titles and bodies, not those of the day the issue was opened.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.dataset import DEV_REPOS, load_corpus, load_rows

MAX_QUERY = 256  # GitHub's limit for the search text, qualifiers not counted
MAX_OR_WORDS = 6  # at most five AND/OR/NOT operators are documented
PER_PAGE = 30
KEEP = 20

_NOT_TEXT = re.compile(r"[^\w\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
_OPERATORS = frozenset({"and", "or", "not"})
_STOP_WORDS_TEXT = """
a an the of to in on for with from by at as is are was were be been it its this that these
those and or not no do does did doesn don can cannot could should would will when while if
then than but so i my we you your after before into via using use used get gets about how
why what which there has have had also only
"""
_STOP_WORDS = frozenset(_STOP_WORDS_TEXT.split())


@dataclass(frozen=True)
class Method:
    search_type: str  # what the request asks for, and what the answer must say
    use_or: bool
    body_chars: int
    seconds_between: float


METHODS: dict[str, Method] = {
    "lexical_and": Method("lexical", False, 0, 2.2),
    "lexical_or": Method("lexical", True, 0, 2.2),
    "hybrid_title": Method("hybrid", False, 0, 6.3),
    "hybrid_title_body": Method("hybrid", False, 200, 6.3),
}


def plain_words(text: str) -> list[str]:
    """Words with every character removed that the search syntax could act on.

    The title is untrusted: without this, a title such as `repo:other/x` would
    change what is searched.
    """
    return [w for w in _NOT_TEXT.sub(" ", text).split() if w.lower() not in _OPERATORS]


def join_within(words: list[str], separator: str, limit: int = MAX_QUERY) -> str:
    text = ""
    for word in words:
        longer = f"{text}{separator}{word}" if text else word
        if len(longer) > limit:
            break
        text = longer
    return text or (words[0][:limit] if words else "")


def search_text(method: Method, title: str, body: str) -> str:
    words = plain_words(title)
    if method.use_or:
        content = [w for w in dict.fromkeys(words) if w.lower() not in _STOP_WORDS and len(w) > 1]
        # No index means no word statistics; the longest words are the best guess at the rare ones.
        chosen = sorted(content or words, key=lambda w: (-len(w), w))[:MAX_OR_WORDS]
        return join_within(chosen, " OR ")
    if method.body_chars:
        words += plain_words(body[: method.body_chars])
    return join_within(words, " ")


def full_query(method: Method, repo: str, created: str, text: str) -> str:
    # The parentheses matter: `repo:x a OR b` searches all of GitHub for b.
    text = f"({text})" if method.use_or else text
    where = " in:title,body" if method.search_type == "lexical" else ""
    return f"repo:{repo} is:issue{where} created:<{created} {text}"


def split_response(raw: str) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Status, lower-case headers and body of `gh api -i` output."""
    head, _, body = raw.replace("\r\n", "\n").partition("\n\n")
    lines = head.split("\n")
    parts = lines[0].split()
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    headers = {
        k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])
    }
    try:
        data = json.loads(body) if body.strip() else {}
    except json.JSONDecodeError:
        data = {}
    return status, headers, data if isinstance(data, dict) else {}


def earlier_numbers(data: dict[str, Any], number: int) -> list[int]:
    return [i["number"] for i in data.get("items", []) if i["number"] < number][:KEEP]


def ask(method: Method, query: str) -> tuple[int, dict[str, str], dict[str, Any], float]:
    args = ["gh", "api", "-i", "-X", "GET", "search/issues", "-f", f"q={query}"]
    args += ["-F", f"per_page={PER_PAGE}"]
    if method.search_type == "lexical":
        args += ["-f", "advanced_search=true"]
    else:
        args += ["-f", f"search_type={method.search_type}"]
    started = time.perf_counter()
    done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)
    elapsed = time.perf_counter() - started
    return *split_response(done.stdout), elapsed


def run_one(method: Method, query: str, number: int) -> dict[str, Any]:
    status = 0
    retried: list[str] = []  # why an answer was asked for again
    for attempt in range(6):
        status, headers, data, elapsed = ask(method, query)
        if status == 200:
            got = data.get("search_type")
            if got != method.search_type and attempt < 2:
                retried.append(f"search_type={got}")
                time.sleep(method.seconds_between)
                continue
            return {
                "status": status,
                "search_type": got,
                "incomplete": data.get("incomplete_results"),
                "candidates": earlier_numbers(data, number),
                "seconds": round(elapsed, 3),
                "tries": attempt + 1,
                "retried": retried,
            }
        if status == 422:
            break  # GitHub cannot parse the query; asking again will not help
        retried.append(f"status={status}")
        reset = headers.get("x-ratelimit-reset", "")
        limited = status in {403, 429} and headers.get("x-ratelimit-remaining") == "0"
        # No status at all means the connection dropped, which passes quickly.
        wait = 5.0 if status == 0 else 10.0 * 2**attempt
        if limited and reset.isdigit():
            wait = float(reset) - time.time() + 2
        time.sleep(min(max(wait, 1.0), 300.0))
    return {
        "status": status,
        "search_type": None,
        "candidates": [],
        "seconds": None,
        "retried": retried,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--per-repo", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("data") / "p2")
    options = parser.parse_args(argv)
    method = METHODS[options.method]
    options.out.mkdir(parents=True, exist_ok=True)
    path = options.out / f"github_{options.method}.jsonl"
    done: set[tuple[str, int]] = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle]
        # An answer that never came is not a miss: drop it here so that it is asked for again.
        answered = [r for r in lines if r["status"] in {200, 422}]
        if len(answered) < len(lines):
            text = "".join(json.dumps(r) + "\n" for r in answered)
            path.write_bytes(text.encode("utf-8"))
        done = {(r["repo"], r["number"]) for r in answered}

    work: dict[str, list[tuple[int, str]]] = {}
    for repo in DEV_REPOS:
        rows = load_rows(repo)
        corpus = load_corpus(repo, max(r.number for r in rows))
        sample = [r.number for r in rows if r.kind == "duplicate"][: options.per_repo]
        work[repo] = []
        for number in sample:
            at = corpus.position[number]
            text = search_text(method, corpus.titles[at], corpus.bodies[at])
            work[repo].append((number, full_query(method, repo, corpus.created[at], text)))

    # One repository after the other within each rank, so a partial run is still balanced.
    order = [(repo, *work[repo][i]) for i in range(options.per_repo) for repo in DEV_REPOS]
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for count, (repo, number, query) in enumerate(order, 1):
            if (repo, number) in done:
                continue
            started = time.monotonic()
            result = run_one(method, query, number)
            handle.write(json.dumps({"repo": repo, "number": number, **result}) + "\n")
            handle.flush()
            if count % 50 == 0:
                print(f"{options.method}: {count}/{len(order)}", flush=True)
            time.sleep(max(0.0, method.seconds_between - (time.monotonic() - started)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
