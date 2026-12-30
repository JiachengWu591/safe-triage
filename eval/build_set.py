"""Turn the raw history in data/raw/ into the frozen backtest sets.

    uv run python -m eval.build_set

Reads only local files written by eval.fetch_issues. Writes:

    eval/gold/v1/<owner>__<name>.jsonl   committed: numbers, split, rank, verdicts, label names
    eval/gold/v1/STATS.json              committed: counts behind docs/reports/P1.md
    data/clean/<owner>__<name>.jsonl     not committed: the text a retriever may see

No issue text and no account name goes into eval/gold/. The rules below are
recorded in docs/DECISIONS.md (D-015) and explained in docs/reports/P1.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.fetch_issues import read_issues, repo_dir

VERSION = "v1"
EVAL_START = "2025-01-01T00:00:00Z"  # "closed as duplicate" was first used in 2024-12
EVAL_END = "2026-12-01T00:00:00Z"  # exclusive; the last month is left for maintainers to catch up
TEST_START = "2026-06-01T00:00:00Z"
AT_CREATION_SECONDS = 60
HUMAN_SIGNAL_SECONDS = 600
SAME_MOMENT_SECONDS = 15
RANK_SEED = "safe-triage-p1-v1"

# repo -> True when every issue of the repository goes to test (D-005)
REPOS: dict[str, bool] = {
    "astral-sh/uv": False,
    "ollama/ollama": False,
    "godotengine/godot": False,
    "clash-verge-rev/clash-verge-rev": False,
    "flutter/flutter": False,
    "1Panel-dev/1Panel": True,
}

# Automation that runs under an ordinary user account, found by listing every
# account that labelled or closed issues in the fetched data (docs/reports/P1.md,
# section 3.2). Names that merely end in "bot" are not enough: several are people.
KNOWN_BOT_USERS: frozenset[str] = frozenset({"fluttergithubbot", "zaniebot"})

KINDS = (
    "duplicate",
    "duplicate_no_earlier",
    "duplicate_other_repo",
    "duplicate_no_target",
    "duplicate_other_signal",
    "duplicate_machine",
    "canonical_with_earlier",
    "not_duplicate",
)

_DUP_LABEL = re.compile(r"dup|重复|重複", re.IGNORECASE)
_HAN = re.compile(r"[\u4e00-\u9fff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_ROBOT = "\U0001f916"
_SLASH_DUPLICATE = re.compile(r"(?:^|\n)\s*/duplicate\b", re.IGNORECASE)

# A whole line that does nothing but declare a duplicate, in the forms GitHub
# itself recognises ("Duplicate of #1") and their common variants.
_REF = r"(?:[\w.-]+/[\w.-]+)?#\d+|https://github\.com/[\w.-]+/[\w.-]+/(?:issues|pull|discussions)/\d+\S*"
_DUP_LINE = re.compile(
    rf"^[ \t>*_-]*(?:closing\s+(?:this\s+)?as\s+(?:a\s+)?)?"
    rf"(?:dup(?:licate[ds]?|e)?(?:\s+of)?|重复(?:于|自)?|同)\s*:?\s*(?:{_REF})[\s.。*_]*$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_time(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def seconds_between(earlier: str, later: str) -> float:
    return (parse_time(later) - parse_time(earlier)).total_seconds()


def actor_kind(actor: dict[str, Any] | None) -> str:
    """'bot', 'human' or 'unknown' (a deleted account)."""
    if actor is None:
        return "unknown"
    login = str(actor.get("login", "")).lower()
    if actor.get("__typename") == "Bot" or login.endswith(("[bot]", "-bot")):
        return "bot"
    if login in KNOWN_BOT_USERS:
        return "bot"
    return "human"


def rank_key(repo: str, number: int) -> str:
    """A fixed pseudo-random order: any prefix of it is a uniform sample."""
    return hashlib.sha256(f"{RANK_SEED}:{repo.lower()}#{number}".encode()).hexdigest()


# --------------------------------------------------------------------------- text


def reference_pattern(repo: str) -> re.Pattern[str]:
    """References to an issue, pull request or discussion of this same repository."""
    escaped = re.escape(repo)
    return re.compile(
        rf"(?<![\w/])(?:{escaped})?#(\d+)\b"
        rf"|https://github\.com/{escaped}/(?:issues|pull|discussions)/(\d+)(?:#[\w-]+)?",
        re.IGNORECASE,
    )


def strip_later_additions(body: str, number: int, repo: str) -> tuple[str, int, int]:
    """Remove what cannot have been in the body when the issue was created.

    Two things go: lines that only declare a duplicate, and references to
    numbers above the issue's own. Issues, pull requests and discussions share
    one counter per repository, so a higher number did not exist yet.
    Returns the text and how many of each were removed.
    """
    text, dup_lines = _DUP_LINE.subn("", body)
    later = 0

    def drop(match: re.Match[str]) -> str:
        nonlocal later
        target = int(match.group(1) or match.group(2))
        if target > number:
            later += 1
            return ""
        return match.group(0)

    text = reference_pattern(repo).sub(drop, text)
    return text, dup_lines, later


def mentioned_numbers(text: str, repo: str) -> set[int]:
    return {int(m.group(1) or m.group(2)) for m in reference_pattern(repo).finditer(text)}


def original_title(title: str, events: list[dict[str, Any]]) -> tuple[str, bool]:
    renames = sorted(
        (e for e in events if e.get("__typename") == "RenamedTitleEvent"),
        key=lambda e: e["createdAt"],
    )
    if renames and renames[0].get("previousTitle") is not None:
        return str(renames[0]["previousTitle"]), True
    return title, False


def is_chinese_title(title: str) -> bool:
    return len(_HAN.findall(title)) >= 2 and not _KANA.search(title)


# --------------------------------------------------------------------------- labels


@dataclass
class LabelView:
    at_creation: list[str] = field(default_factory=list)
    gold: list[str] = field(default_factory=list)
    human_then_removed: list[str] = field(default_factory=list)
    bot_events: int = 0
    unknown_events: int = 0
    human_events_within_window: int = 0  # by a person, 5 to 60 seconds after creation
    human_events_after: int = 0


def label_view(issue: dict[str, Any], events: list[dict[str, Any]]) -> LabelView:
    """Which labels a person added after creation and are still on the issue."""
    view = LabelView()
    current = {label["name"] for label in issue["labels"]["nodes"]}
    at_creation: set[str] = set()
    human_after: set[str] = set()
    for event in sorted(
        (e for e in events if e.get("__typename") == "LabeledEvent"), key=lambda e: e["createdAt"]
    ):
        if not event.get("label"):
            continue
        name = event["label"]["name"]
        delay = seconds_between(issue["createdAt"], event["createdAt"])
        kind = actor_kind(event.get("actor"))
        if delay <= AT_CREATION_SECONDS:
            at_creation.add(name)
            if kind == "human" and delay > 5:
                view.human_events_within_window += 1
        elif kind == "bot":
            view.bot_events += 1
        elif kind == "unknown":
            view.unknown_events += 1
        else:
            view.human_events_after += 1
            human_after.add(name)
    view.at_creation = sorted(at_creation)
    view.gold = sorted(n for n in human_after if n in current and n not in at_creation)
    view.human_then_removed = sorted(n for n in human_after if n not in current)
    return view


# --------------------------------------------------------------------------- duplicates


@dataclass
class DuplicateView:
    closed_as_duplicate: bool = False
    target: int | None = None  # duplicateOf, when it is in the same repository
    target_other_repo: bool = False
    other_signal: bool = False  # a person's duplicate label or mark, without the close reason
    judge: str = ""  # human | human_via_bot | bot | robot_comment | unknown
    closed_by_author: bool = False
    close_time: str | None = None
    bot_mentions: set[int] = field(default_factory=set)  # numbers a bot named before the close


def marks_this_issue(event: dict[str, Any], number: int) -> bool:
    """A "marked as duplicate" event that says this issue is the duplicate.

    The same event also shows up on the other issue's timeline, where its
    `canonical` is that issue itself; those say nothing about this one.
    """
    if event.get("__typename") != "MarkedAsDuplicateEvent":
        return False
    canonical = event.get("canonical")
    return canonical is not None and canonical.get("number") != number


def duplicate_view(
    issue: dict[str, Any],
    events: list[dict[str, Any]],
    comments: list[dict[str, Any]],
    repo: str,
) -> DuplicateView:
    view = DuplicateView()
    view.closed_as_duplicate = issue["state"] == "CLOSED" and issue["stateReason"] == "DUPLICATE"
    target = issue.get("duplicateOf")
    if view.closed_as_duplicate and target:
        if target["repository"]["nameWithOwner"].lower() == repo.lower():
            view.target = int(target["number"])
        else:
            view.target_other_repo = True

    ordered = sorted(events, key=lambda e: e["createdAt"])
    closes = [e for e in ordered if e.get("__typename") == "ClosedEvent"]
    dup_closes = [e for e in closes if e.get("stateReason") == "DUPLICATE"]
    candidates = dup_closes or closes
    close = candidates[-1] if candidates else None

    if not view.closed_as_duplicate:
        marks = 0
        for event in ordered:
            if marks_this_issue(event, int(issue["number"])):
                marks += 1 if actor_kind(event.get("actor")) == "human" else 0
            elif event.get("__typename") == "UnmarkedAsDuplicateEvent":
                marks = 0
        current = {label["name"] for label in issue["labels"]["nodes"]}
        human_dup_label = any(
            e.get("__typename") == "LabeledEvent"
            and e.get("label")
            and _DUP_LABEL.search(e["label"]["name"])
            and e["label"]["name"] in current
            and actor_kind(e.get("actor")) == "human"
            and seconds_between(issue["createdAt"], e["createdAt"]) > AT_CREATION_SECONDS
            for e in ordered
        )
        view.other_signal = marks > 0 or human_dup_label
        return view

    if close is None:
        view.judge = "unknown"
        return view
    view.close_time = close["createdAt"]
    closer = close.get("actor")
    kind = actor_kind(closer)
    author = issue.get("author")
    view.closed_by_author = bool(closer and author and closer["login"] == author["login"])

    before = [c for c in comments if c["createdAt"] <= close["createdAt"]]
    for comment in before:
        if actor_kind(comment.get("author")) == "bot":
            view.bot_mentions |= mentioned_numbers(comment.get("body") or "", repo)
    view.bot_mentions.discard(int(issue["number"]))

    if kind == "human":
        own = [
            c
            for c in comments
            if c.get("author")
            and closer
            and c["author"]["login"] == closer["login"]
            and abs(seconds_between(c["createdAt"], close["createdAt"])) <= SAME_MOMENT_SECONDS
        ]
        robot = any((c.get("body") or "").lstrip().startswith(_ROBOT) for c in own)
        view.judge = "robot_comment" if robot else "human"
    elif kind == "bot":
        slash = any(
            actor_kind(c.get("author")) == "human" and _SLASH_DUPLICATE.search(c.get("body") or "")
            for c in before
        )
        marked = any(
            actor_kind(e.get("actor")) == "human"
            and 0 <= seconds_between(e["createdAt"], close["createdAt"]) <= HUMAN_SIGNAL_SECONDS
            and (
                marks_this_issue(e, int(issue["number"]))
                or (
                    e.get("__typename") == "LabeledEvent"
                    and e.get("label")
                    and _DUP_LABEL.search(e["label"]["name"])
                )
            )
            for e in ordered
        )
        view.judge = "human_via_bot" if slash or marked else "bot"
    else:
        view.judge = "unknown"
    return view


def build_clusters(edges: dict[int, int]) -> dict[int, list[int]]:
    """Connected components of the duplicateOf links. Returns member -> sorted members."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for source, target in edges.items():
        root_a, root_b = find(source), find(target)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)
    groups: dict[int, list[int]] = defaultdict(list)
    for member in parent:
        groups[find(member)].append(member)
    clusters: dict[int, list[int]] = {}
    for members in groups.values():
        members.sort()
        for member in members:
            clusters[member] = members
    return clusters


def classify(view: DuplicateView, number: int, cluster: list[int] | None) -> tuple[str, list[int]]:
    """The verdict for one issue and, for a duplicate, every earlier member of its cluster.

    "Earlier" means a lower number: that is what existed in this repository
    when the issue arrived, and it is what the act job checks.
    """
    earlier = [m for m in (cluster or []) if m < number]
    if view.closed_as_duplicate:
        if view.judge in {"bot", "robot_comment"}:
            return "duplicate_machine", []
        if view.target is None:
            return ("duplicate_other_repo" if view.target_other_repo else "duplicate_no_target"), []
        if not earlier:
            return "duplicate_no_earlier", []
        return "duplicate", earlier
    if view.other_signal:
        return "duplicate_other_signal", []
    if earlier:
        return "canonical_with_earlier", earlier
    return "not_duplicate", []


# --------------------------------------------------------------------------- one repository


def load_details(path: Path) -> dict[str, dict[int, Any]]:
    details: dict[str, dict[int, Any]] = {"timeline": {}, "comments": {}, "edits": {}}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    details[row["kind"]][row["number"]] = row["data"]
    return details


def issue_events(issue: dict[str, Any], details: dict[str, dict[int, Any]]) -> list[dict[str, Any]]:
    events = [e for e in issue.get("timelineItems", {}).get("nodes", []) if e]
    events += details["timeline"].get(issue["number"], [])
    return events


def first_revision(issue: dict[str, Any], details: dict[str, dict[int, Any]]) -> str | None:
    """The body as first submitted, when GitHub still has the edit history."""
    data = details["edits"].get(issue["number"])
    if not data or not issue.get("includesCreatedEdit"):
        return None
    nodes = [n for n in data["userContentEdits"]["nodes"] if n]
    if not nodes:
        return None
    oldest = min(nodes, key=lambda n: n["editedAt"])
    if oldest.get("diff") is None:
        return None
    if abs(seconds_between(issue["createdAt"], oldest["editedAt"])) > 2:
        return None
    return str(oldest["diff"])


def size_bucket(size: int) -> str:
    if size <= 3:
        return str(size)
    if size <= 5:
        return "4-5"
    if size <= 10:
        return "6-10"
    return "11+"


def build_repo(
    repo: str, test_only: bool, data: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw = repo_dir(data, repo)
    issues = read_issues(raw)
    details = load_details(raw / "details.jsonl")
    state = json.loads((raw / "state.json").read_text(encoding="utf-8"))
    if not (state.get("issues_done") and state.get("details_done")):
        raise SystemExit(f"{repo}: the fetch is not finished")

    # Links between issues, over the whole history.
    edges: dict[int, int] = {}
    views: dict[int, DuplicateView] = {}
    for number, issue in issues.items():
        view = duplicate_view(
            issue,
            issue_events(issue, details),
            [
                c
                for c in details["comments"].get(number, {}).get("comments", {}).get("nodes", [])
                if c
            ],
            repo,
        )
        views[number] = view
        heavy = bool(issue.get("_heavy"))
        machine = heavy and view.judge in {"bot", "robot_comment"}
        if view.target is not None and view.target != number and not machine:
            edges[number] = view.target
    clusters = build_clusters(edges)

    stats: dict[str, Any] = {
        "snapshot_started_at": state["started_at"],
        "snapshot_finished_at": state.get("finished_at"),
        "issues_fetched": len(issues),
        "issues_reported_by_github": state.get("total_count_seen"),
        "duplicate_links_all_time": len(edges),
        "test_only": test_only,
    }
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    label_counts: dict[str, Counter[str]] = {"dev": Counter(), "test": Counter()}
    rows: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []

    for number in sorted(issues):
        issue = issues[number]
        in_eval = EVAL_START <= issue["createdAt"] < EVAL_END and bool(issue.get("_heavy"))
        events = issue_events(issue, details)
        body = issue.get("body") or ""
        title = issue["title"]
        source = "current"
        if in_eval:
            title, renamed = original_title(title, events)
            counters["text"]["title_renamed"] += renamed
            original = first_revision(issue, details)
            if issue.get("lastEditedAt"):
                counters["text"]["body_edited"] += 1
            if original is not None:
                source = "original"
                counters["text"]["original_body_recovered"] += 1
                counters["text"]["original_differs"] += original != body
                _, dup_lines, later = strip_later_additions(body, number, repo)
                counters["text"]["edited_in_duplicate_line"] += dup_lines > 0
                counters["text"]["edited_in_later_reference"] += later > 0
                body = original
        if source == "current" and issue.get("lastEditedAt"):
            body, dup_lines, later = strip_later_additions(body, number, repo)
            where = "eval" if in_eval else "corpus"
            counters["text"][f"{where}_edited_without_history"] += 1
            counters["text"][f"{where}_stripped_duplicate_line"] += dup_lines > 0
            counters["text"][f"{where}_stripped_later_reference"] += later > 0
            if dup_lines or later:
                source = "current_stripped"
        clean.append(
            {
                "number": number,
                "created_at": issue["createdAt"],
                "title": title,
                "body": body,
                "in_eval": in_eval,
                "text_source": source,
            }
        )
        if not in_eval:
            continue

        split = "test" if test_only or issue["createdAt"] >= TEST_START else "dev"
        view = views[number]
        kind, answers = classify(view, number, clusters.get(number))
        labels = label_view(issue, events)
        flags: list[str] = []
        if kind == "duplicate":
            if view.target is not None and view.target > number:
                flags.append("target_later")
            if view.bot_mentions & (set(answers) | {view.target}):
                flags.append("bot_hint")
            if view.closed_by_author:
                flags.append("closed_by_author")
            if view.judge == "human_via_bot":
                flags.append("human_via_bot")
            if view.judge == "unknown":
                flags.append("closer_unknown")
        if actor_kind(issue.get("author")) == "bot":
            flags.append("bot_author")

        row: dict[str, Any] = {"number": number, "split": split, "kind": kind}
        if view.target is not None and kind.startswith("duplicate"):
            row["target"] = view.target
        if answers:
            row["answers"] = answers
        row["labels"] = labels.gold
        row["at_creation"] = labels.at_creation
        if flags:
            row["flags"] = flags
        rows.append(row)

        tally = counters[split]
        tally["issues"] += 1
        tally[f"kind:{kind}"] += 1
        tally["closed_as_duplicate"] += view.closed_as_duplicate
        tally["open"] += issue["state"] == "OPEN"
        tally["chinese_title"] += is_chinese_title(title)
        tally["bot_author"] += "bot_author" in flags
        tally["with_gold_label"] += bool(labels.gold)
        tally["with_label_at_creation"] += bool(labels.at_creation)
        tally["with_human_label_later_removed"] += bool(labels.human_then_removed)
        tally["label_events_bot"] += labels.bot_events
        tally["label_events_unknown_actor"] += labels.unknown_events
        tally["label_events_human_5_to_60s"] += labels.human_events_within_window
        tally["label_events_human_after"] += labels.human_events_after
        tally["timeline_over_100_events"] += bool(issue["timelineItems"]["pageInfo"]["hasNextPage"])
        if view.closed_as_duplicate:
            tally[f"judge:{view.judge}"] += 1
        if kind == "duplicate":
            for flag in flags:
                tally[f"duplicate_flag:{flag}"] += 1
            tally[f"answers:{size_bucket(len(answers))}"] += 1
            tally["duplicate_days_to_close_over_30"] += bool(
                view.close_time
                and seconds_between(issue["createdAt"], view.close_time) > 30 * 86400
            )
        for name in labels.gold:
            label_counts[split][name] += 1

    # rank inside each split
    for split in ("dev", "test"):
        members = [r for r in rows if r["split"] == split]
        members.sort(key=lambda r: rank_key(repo, r["number"]))
        for position, row in enumerate(members, 1):
            row["rank"] = position

    sizes = Counter(size_bucket(len(m)) for k, m in clusters.items() if k == m[0])
    inversions = 0
    previous = ""
    for number in sorted(issues):
        created = issues[number]["createdAt"]
        if created < previous:
            inversions += 1
        previous = max(previous, created)
    stats.update(
        {
            "splits": {k: dict(sorted(v.items())) for k, v in counters.items() if k != "text"},
            "text": dict(sorted(counters["text"].items())),
            "clusters_all_time": {
                "count": sum(sizes.values()),
                "by_size": dict(sorted(sizes.items())),
                "largest": max((len(m) for m in clusters.values()), default=0),
            },
            "labels": {
                split: {"distinct": len(c), "top": c.most_common(25)}
                for split, c in label_counts.items()
            },
            "created_before_a_lower_number": inversions,
            "repository_labels": len(
                json.loads((raw / "labels.json").read_text(encoding="utf-8"))["labels"]
            ),
        }
    )
    return rows, clean, stats


def dump_rows(path: Path, rows: list[dict[str, Any]]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("eval") / "gold" / VERSION)
    options = parser.parse_args(argv)
    options.out.mkdir(parents=True, exist_ok=True)
    (options.data / "clean").mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {
        "version": VERSION,
        "eval_start": EVAL_START,
        "eval_end_exclusive": EVAL_END,
        "test_start": TEST_START,
        "at_creation_seconds": AT_CREATION_SECONDS,
        "rank_seed": RANK_SEED,
        "repos": {},
        "sha256": {},
    }
    for repo, test_only in REPOS.items():
        rows, clean, repo_stats = build_repo(repo, test_only, options.data)
        name = repo.replace("/", "__") + ".jsonl"
        stats["sha256"][name] = dump_rows(options.out / name, rows)
        stats["repos"][repo] = repo_stats
        with (options.data / "clean" / name).open("w", encoding="utf-8", newline="\n") as handle:
            for row in clean:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{repo}: {len(rows)} rows", flush=True)
    (options.out / "STATS.json").write_bytes(
        (json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
