"""Download a public repository's issue history into data/raw/ (never committed).

Read-only: every call is a GraphQL query. Nothing is written to the repository
being read. Authentication is whatever `gh` is logged in with on this machine;
this script never sees or stores a token.

    uv run python -m eval.fetch_issues owner/name

Two passes, both resumable (re-run the same command after an interruption):

1. `issues`: every issue, newest first. Issues created on or after EVAL_START
   are fetched with their label, close, duplicate and rename events; older ones
   only with the fields a retrieval corpus needs.
2. `details`: follow-ups for single issues: the rest of a long timeline, the
   first comments of issues that look like duplicates, and the first revision
   of bodies that were edited after creation.

Output, under data/raw/<owner>__<name>/:
    issues.jsonl    one issue per line (a re-fetched page may repeat a number;
                    readers keep the last line for each number)
    details.jsonl   one follow-up per line: {"number", "kind", "data"}
    labels.json     the repository's label names
    state.json      where to resume
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EVAL_START = "2025-01-01T00:00:00Z"
HEAVY_PAGE = 40
LIGHT_PAGE = 100
MIN_PAGE = 5
LOW_WATER = 200  # GraphQL points left at which a run waits for the hourly reset
MAX_ATTEMPTS = 8

_ACTOR = "{ __typename login }"

_TIMELINE_TYPES = (
    "[LABELED_EVENT, UNLABELED_EVENT, CLOSED_EVENT, REOPENED_EVENT, MARKED_AS_DUPLICATE_EVENT, "
    "UNMARKED_AS_DUPLICATE_EVENT, RENAMED_TITLE_EVENT, TRANSFERRED_EVENT]"
)

_TIMELINE_NODES = f"""
  pageInfo {{ hasNextPage endCursor }}
  nodes {{ __typename
    ... on LabeledEvent {{ createdAt label {{ name }} actor {_ACTOR} }}
    ... on UnlabeledEvent {{ createdAt label {{ name }} actor {_ACTOR} }}
    ... on ClosedEvent {{ createdAt stateReason actor {_ACTOR} }}
    ... on ReopenedEvent {{ createdAt actor {_ACTOR} }}
    ... on MarkedAsDuplicateEvent {{ createdAt isCrossRepository actor {_ACTOR}
      canonical {{ __typename
        ... on Issue {{ number repository {{ nameWithOwner }} }}
        ... on PullRequest {{ number repository {{ nameWithOwner }} }} }} }}
    ... on UnmarkedAsDuplicateEvent {{ createdAt actor {_ACTOR} }}
    ... on RenamedTitleEvent {{ createdAt previousTitle currentTitle actor {_ACTOR} }}
    ... on TransferredEvent {{ createdAt }}
  }}
"""

_CORE_FIELDS = f"""
  number title body createdAt closedAt state stateReason lastEditedAt includesCreatedEdit
  author {_ACTOR}
  labels(first: 50) {{ nodes {{ name }} }}
  duplicateOf {{ number createdAt repository {{ nameWithOwner }} }}
"""

_ISSUES_QUERY = """
query($owner: String!, $name: String!, $n: Int!, $after: String, $dir: OrderDirection!) {
  repository(owner: $owner, name: $name) {
    issues(first: $n, after: $after, orderBy: {field: CREATED_AT, direction: $dir}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes { %s }
    }
  }
  rateLimit { cost remaining resetAt }
}
"""

HEAVY_QUERY = _ISSUES_QUERY % (
    _CORE_FIELDS
    + "comments { totalCount }\n"
    + f"timelineItems(first: 100, itemTypes: {_TIMELINE_TYPES}) {{ {_TIMELINE_NODES} }}"
)
LIGHT_QUERY = _ISSUES_QUERY % _CORE_FIELDS

_LABELS_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    labels(first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes { name description }
    }
  }
  rateLimit { cost remaining resetAt }
}
"""

_TIMELINE_MORE_QUERY = f"""
query($owner: String!, $name: String!, $number: Int!, $after: String) {{
  repository(owner: $owner, name: $name) {{
    issue(number: $number) {{
      timelineItems(first: 100, after: $after, itemTypes: {_TIMELINE_TYPES}) {{ {_TIMELINE_NODES} }}
    }}
  }}
  rateLimit {{ cost remaining resetAt }}
}}
"""

# Follow-ups are batched with one alias per issue.
DETAIL_FIELDS = {
    "comments": (
        "comments(first: 100) { totalCount pageInfo { hasNextPage } "
        f"nodes {{ createdAt body author {_ACTOR} }} }}"
    ),
    "edits": "userContentEdits(last: 1) { totalCount nodes { createdAt editedAt deletedAt diff } }",
}
DETAIL_BATCH = {"comments": 15, "edits": 25}


class FetchError(Exception):
    pass


def gh_graphql(query: str, variables: dict[str, str | int | None]) -> dict[str, Any]:
    """One GraphQL call through the gh CLI, with retries and rate-limit waits."""
    args = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        if value is None:
            continue
        args += ["-F" if isinstance(value, int) else "-f", f"{key}={value}"]
    last = ""
    for attempt in range(MAX_ATTEMPTS):
        done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)
        last = (done.stderr or "")[:300]
        payload: dict[str, Any] | None = None
        if done.stdout:
            try:
                payload = json.loads(done.stdout)
            except json.JSONDecodeError:
                payload = None
        if payload is not None and payload.get("data") and not payload.get("errors"):
            data: dict[str, Any] = payload["data"]
            wait_for_quota(data.get("rateLimit"))
            return data
        if payload is not None and payload.get("errors"):
            last = json.dumps(payload["errors"])[:300]
        lowered = last.lower()
        limited = "rate limit" in lowered
        pause = 90.0 * (attempt + 1) if limited else min(120.0, 5.0 * 2**attempt)
        print(f"  retry {attempt + 1}/{MAX_ATTEMPTS} in {pause:.0f}s: {last[:160]!r}", flush=True)
        time.sleep(pause)
    raise FetchError(last)


def wait_for_quota(rate: dict[str, Any] | None) -> None:
    if not rate or rate["remaining"] >= LOW_WATER:
        return
    reset = dt.datetime.fromisoformat(rate["resetAt"].replace("Z", "+00:00"))
    pause = max(0.0, (reset - dt.datetime.now(dt.UTC)).total_seconds()) + 10.0
    print(f"  quota low ({rate['remaining']} left), sleeping {pause:.0f}s", flush=True)
    time.sleep(pause)


def read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def write_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def append_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file. A torn last line (an interrupted write) is skipped."""
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def read_issues(out: Path) -> dict[int, dict[str, Any]]:
    """All fetched issues by number. The newest-first file wins over the oldest-first one,
    and inside a file the last line for a number wins."""
    issues: dict[int, dict[str, Any]] = {}
    for name in ("issues_old.jsonl", "issues_old_desc.jsonl", "issues.jsonl"):
        for row in read_jsonl(out / name):
            issues[row["number"]] = row
    return issues


def fetch_labels(owner: str, name: str, out: Path) -> None:
    target = out / "labels.json"
    if target.exists():
        return
    labels: list[dict[str, Any]] = []
    after: str | None = None
    while True:
        data = gh_graphql(_LABELS_QUERY, {"owner": owner, "name": name, "after": after})
        page = data["repository"]["labels"]
        labels += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
    write_json(target, {"labels": labels})


def fetch_issue_pages(owner: str, name: str, out: Path) -> None:
    state_path = out / "state.json"
    state = read_json(
        state_path,
        {
            "started_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "eval_start": EVAL_START,
            "cursor": None,
            "heavy": True,
            "fetched": 0,
            "issues_done": False,
        },
    )
    write_json(state_path, state)
    page_size = HEAVY_PAGE if state["heavy"] else LIGHT_PAGE
    while not state["issues_done"]:
        query = HEAVY_QUERY if state["heavy"] else LIGHT_QUERY
        try:
            data = gh_graphql(
                query,
                {
                    "owner": owner,
                    "name": name,
                    "n": page_size,
                    "after": state["cursor"],
                    "dir": "DESC",
                },
            )
        except FetchError:
            if page_size <= MIN_PAGE:
                raise
            page_size = max(MIN_PAGE, page_size // 2)
            print(f"  page size down to {page_size}", flush=True)
            continue
        page = data["repository"]["issues"]
        nodes = [node for node in page["nodes"] if node]
        for node in nodes:
            node["_heavy"] = state["heavy"]
        append_lines(out / "issues.jsonl", nodes)
        state["fetched"] += len(nodes)
        state["cursor"] = page["pageInfo"]["endCursor"]
        state["issues_done"] = not page["pageInfo"]["hasNextPage"]
        state["total_count_seen"] = page["totalCount"]
        if state["heavy"] and nodes and nodes[-1]["createdAt"] < EVAL_START:
            state["heavy"] = False
            page_size = LIGHT_PAGE
            if (out / "state_old.json").exists():
                # The oldest-first pass covers everything before EVAL_START.
                state["issues_done"] = True
        elif page_size < (HEAVY_PAGE if state["heavy"] else LIGHT_PAGE):
            page_size = min(page_size * 2, HEAVY_PAGE if state["heavy"] else LIGHT_PAGE)
        write_json(state_path, state)
        oldest = nodes[-1]["createdAt"][:10] if nodes else "-"
        print(
            f"{owner}/{name}: {state['fetched']}/{page['totalCount']} issues, back to {oldest}, "
            f"quota {data['rateLimit']['remaining']}",
            flush=True,
        )


def fetch_old_pages(owner: str, name: str, out: Path) -> None:
    """Everything created before EVAL_START, oldest first, without events.

    Optional: run it next to the main pass on a large repository. The main
    pass stops at EVAL_START when it finds this pass's state file.
    """
    state_path = out / "state_old.json"
    state = read_json(state_path, {"cursor": None, "fetched": 0, "done": False})
    write_json(state_path, state)
    page_size = LIGHT_PAGE
    while not state["done"]:
        try:
            data = gh_graphql(
                LIGHT_QUERY,
                {
                    "owner": owner,
                    "name": name,
                    "n": page_size,
                    "after": state["cursor"],
                    "dir": "ASC",
                },
            )
        except FetchError:
            if page_size <= MIN_PAGE:
                raise
            page_size = max(MIN_PAGE, page_size // 2)
            print(f"  page size down to {page_size}", flush=True)
            continue
        page = data["repository"]["issues"]
        nodes = [node for node in page["nodes"] if node and node["createdAt"] < EVAL_START]
        for node in nodes:
            node["_heavy"] = False
        append_lines(out / "issues_old.jsonl", nodes)
        state["fetched"] += len(nodes)
        state["cursor"] = page["pageInfo"]["endCursor"]
        reached = any(node and node["createdAt"] >= EVAL_START for node in page["nodes"])
        state["done"] = reached or not page["pageInfo"]["hasNextPage"]
        page_size = min(page_size * 2, LIGHT_PAGE)
        write_json(state_path, state)
        newest = nodes[-1]["createdAt"][:10] if nodes else "-"
        print(
            f"{owner}/{name}: {state['fetched']} old issues, up to {newest}, "
            f"quota {data['rateLimit']['remaining']}",
            flush=True,
        )


def last_created(path: Path) -> str | None:
    """createdAt of the last complete line of a file another process may be appending to."""
    if not path.exists():
        return None
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - 4_000_000))
        lines = handle.read().split(b"\n")
    for raw in reversed(lines[:-1]):
        try:
            return str(json.loads(raw.decode("utf-8"))["createdAt"])
        except (ValueError, KeyError):
            continue
    return None


def fetch_old_desc_pages(owner: str, name: str, out: Path) -> None:
    """Meet the oldest-first pass half way: continue the main pass's cursor
    into the years before EVAL_START, newest first, until the two overlap."""
    main_state = read_json(out / "state.json", {})
    if not main_state.get("issues_done"):
        raise SystemExit("run this once the main pass has reached EVAL_START")
    state_path = out / "state_old_desc.json"
    state = read_json(state_path, {"cursor": main_state["cursor"], "fetched": 0, "done": False})
    write_json(state_path, state)
    page_size = LIGHT_PAGE
    while not state["done"]:
        try:
            data = gh_graphql(
                LIGHT_QUERY,
                {
                    "owner": owner,
                    "name": name,
                    "n": page_size,
                    "after": state["cursor"],
                    "dir": "DESC",
                },
            )
        except FetchError:
            if page_size <= MIN_PAGE:
                raise
            page_size = max(MIN_PAGE, page_size // 2)
            continue
        page = data["repository"]["issues"]
        nodes = [node for node in page["nodes"] if node]
        for node in nodes:
            node["_heavy"] = False
        append_lines(out / "issues_old_desc.jsonl", nodes)
        state["fetched"] += len(nodes)
        state["cursor"] = page["pageInfo"]["endCursor"]
        frontier = last_created(out / "issues_old.jsonl")
        met = bool(frontier and nodes and nodes[-1]["createdAt"] <= frontier)
        state["done"] = met or not page["pageInfo"]["hasNextPage"]
        page_size = min(page_size * 2, LIGHT_PAGE)
        write_json(state_path, state)
        oldest = nodes[-1]["createdAt"][:10] if nodes else "-"
        print(
            f"{owner}/{name}: {state['fetched']} old issues (newest first), back to {oldest}, "
            f"other pass at {frontier and frontier[:10]}, quota {data['rateLimit']['remaining']}",
            flush=True,
        )


def looks_like_duplicate(issue: dict[str, Any]) -> bool:
    """Wide on purpose: this only decides whose comments are worth fetching."""
    if issue.get("stateReason") == "DUPLICATE" or issue.get("duplicateOf"):
        return True
    names = [label["name"] for label in issue["labels"]["nodes"]]
    for event in issue.get("timelineItems", {}).get("nodes", []):
        kind = event.get("__typename")
        if kind == "MarkedAsDuplicateEvent":
            return True
        if kind == "LabeledEvent" and event.get("label"):
            names.append(event["label"]["name"])
    return any("dup" in name.lower() or "重复" in name for name in names)


def read_done_details(path: Path) -> set[tuple[int, str]]:
    return {(row["number"], row["kind"]) for row in read_jsonl(path)}


def fetch_details(owner: str, name: str, out: Path) -> None:
    issues = read_issues(out)
    details_path = out / "details.jsonl"
    done = read_done_details(details_path)
    eval_issues = [i for i in issues.values() if i["createdAt"] >= EVAL_START and i.get("_heavy")]

    long_timelines = [
        i
        for i in eval_issues
        if i["timelineItems"]["pageInfo"]["hasNextPage"] and (i["number"], "timeline") not in done
    ]
    for count, issue in enumerate(long_timelines, 1):
        events: list[dict[str, Any]] = []
        after: str | None = issue["timelineItems"]["pageInfo"]["endCursor"]
        while True:
            data = gh_graphql(
                _TIMELINE_MORE_QUERY,
                {"owner": owner, "name": name, "number": issue["number"], "after": after},
            )
            page = data["repository"]["issue"]["timelineItems"]
            events += [node for node in page["nodes"] if node]
            if not page["pageInfo"]["hasNextPage"]:
                break
            after = page["pageInfo"]["endCursor"]
        append_lines(
            details_path, [{"number": issue["number"], "kind": "timeline", "data": events}]
        )
        print(f"{owner}/{name}: long timelines {count}/{len(long_timelines)}", flush=True)

    wanted = {
        "comments": [i["number"] for i in eval_issues if looks_like_duplicate(i)],
        "edits": [i["number"] for i in eval_issues if i["lastEditedAt"]],
    }
    for kind, numbers in wanted.items():
        todo = sorted(n for n in numbers if (n, kind) not in done)
        batch = DETAIL_BATCH[kind]
        position = 0
        while position < len(todo):
            chunk = todo[position : position + batch]
            aliases = "\n".join(
                f"i{n}: issue(number: {n}) {{ {DETAIL_FIELDS[kind]} }}" for n in chunk
            )
            query = (
                "query($owner: String!, $name: String!) { "
                f"repository(owner: $owner, name: $name) {{ {aliases} }} "
                "rateLimit { cost remaining resetAt } }"
            )
            try:
                data = gh_graphql(query, {"owner": owner, "name": name})
            except FetchError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                print(f"  {kind} batch down to {batch}", flush=True)
                continue
            append_lines(
                details_path,
                [{"number": n, "kind": kind, "data": data["repository"][f"i{n}"]} for n in chunk],
            )
            position += len(chunk)
            print(
                f"{owner}/{name}: {kind} {position}/{len(todo)}, "
                f"quota {data['rateLimit']['remaining']}",
                flush=True,
            )

    state_path = out / "state.json"
    state = read_json(state_path, {})
    state["details_done"] = True
    state["finished_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    write_json(state_path, state)


def repo_dir(data: Path, repo: str) -> Path:
    owner, name = repo.split("/")
    return data / "raw" / f"{owner}__{name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", help="owner/name of a public repository")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--skip-details", action="store_true")
    parser.add_argument(
        "--old-first",
        action="store_true",
        help="only fetch issues created before the evaluation period, oldest first",
    )
    parser.add_argument(
        "--old-desc",
        action="store_true",
        help="like --old-first but newest first, starting where the main pass stopped",
    )
    options = parser.parse_args(argv)
    owner, name = options.repo.split("/")
    out = repo_dir(options.data, options.repo)
    out.mkdir(parents=True, exist_ok=True)
    if options.old_desc:
        fetch_old_desc_pages(owner, name, out)
        print(f"{options.repo}: old issues (newest first) done", flush=True)
        return 0
    if options.old_first:
        fetch_old_pages(owner, name, out)
        print(f"{options.repo}: old issues done", flush=True)
        return 0
    fetch_labels(owner, name, out)
    fetch_issue_pages(owner, name, out)
    if not options.skip_details:
        fetch_details(owner, name, out)
    print(f"{options.repo}: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
