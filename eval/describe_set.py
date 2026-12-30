"""Print the tables of docs/reports/P1.md from the committed files in eval/gold/.

    uv run python -m eval.describe_set            # every table
    uv run python -m eval.describe_set --sample   # the 30 answers to check by hand

Reads nothing but eval/gold/<version>/, so anyone with a clone can re-run it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from eval.build_set import KINDS, REPOS, VERSION, rank_key

SPLITS = ("dev", "test")
SAMPLE_PER_REPO = 5


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - half) / denominator, (centre + half) / denominator


def rate(successes: int, total: int) -> str:
    """'k/n = p% [lo, hi]', the three things every reported rate needs."""
    if total == 0:
        return "0/0"
    low, high = wilson(successes, total)
    return (
        f"{successes}/{total} = {100 * successes / total:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"
    )


def load_rows(gold: Path, repo: str) -> list[dict[str, Any]]:
    path = gold / (repo.replace("/", "__") + ".jsonl")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def describe(gold: Path) -> str:
    stats = json.loads((gold / "STATS.json").read_text(encoding="utf-8"))
    out: list[str] = []

    out.append("### A. Issues per repository and split\n")
    rows = []
    for repo in REPOS:
        s = stats["repos"][repo]
        for split in SPLITS:
            c = s["splits"].get(split)
            if not c:
                continue
            n = c["issues"]
            rows.append(
                [
                    repo,
                    split,
                    str(n),
                    rate(c["open"], n),
                    rate(c["chinese_title"], n),
                    str(c["bot_author"]),
                ]
            )
    out.append(
        table(["repo", "split", "issues", "still open", "Chinese title", "bot author"], rows)
    )

    out.append("### B. Fetched history\n")
    rows = [
        [
            repo,
            str(stats["repos"][repo]["issues_fetched"]),
            str(stats["repos"][repo]["issues_reported_by_github"]),
            stats["repos"][repo]["snapshot_started_at"][:16],
            str(stats["repos"][repo]["duplicate_links_all_time"]),
            str(stats["repos"][repo]["repository_labels"]),
            str(stats["repos"][repo]["created_before_a_lower_number"]),
        ]
        for repo in REPOS
    ]
    out.append(
        table(
            [
                "repo",
                "issues fetched",
                "issues GitHub reported",
                "snapshot (UTC)",
                "duplicate links",
                "labels",
                "number/date inversions",
            ],
            rows,
        )
    )

    out.append("### C. Verdicts\n")
    rows = []
    for repo in REPOS:
        for split in SPLITS:
            c = stats["repos"][repo]["splits"].get(split)
            if not c:
                continue
            n = c["issues"]
            rows.append(
                [
                    repo,
                    split,
                    rate(c["closed_as_duplicate"], n),
                    rate(c.get("kind:duplicate", 0), n),
                ]
                + [str(c.get(f"kind:{k}", 0)) for k in KINDS[1:]]
            )
    out.append(
        table(["repo", "split", "closed as duplicate", "duplicate (gold)"] + list(KINDS[1:]), rows)
    )

    out.append("### D. How many earlier issues count as right, per gold duplicate\n")
    buckets = ["1", "2", "3", "4-5", "6-10", "11+"]
    rows = []
    for repo in REPOS:
        for split in SPLITS:
            c = stats["repos"][repo]["splits"].get(split)
            if c:
                rows.append([repo, split] + [str(c.get(f"answers:{b}", 0)) for b in buckets])
    out.append(table(["repo", "split"] + buckets, rows))

    out.append("### E. Clusters over the whole history\n")
    rows = []
    for repo in REPOS:
        c = stats["repos"][repo]["clusters_all_time"]
        rows.append(
            [repo, str(c["count"])]
            + [str(c["by_size"].get(b, 0)) for b in buckets[1:]]
            + [str(c["largest"])]
        )
    out.append(table(["repo", "clusters"] + [f"size {b}" for b in buckets[1:]] + ["largest"], rows))

    out.append("### F. Who judged, and flags on gold duplicates\n")
    judges = ["human", "human_via_bot", "bot", "robot_comment", "unknown"]
    flags = ["closed_by_author", "bot_hint", "target_later", "closer_unknown"]
    rows = []
    for repo in REPOS:
        for split in SPLITS:
            c = stats["repos"][repo]["splits"].get(split)
            if not c:
                continue
            gold_n = c.get("kind:duplicate", 0)
            rows.append(
                [repo, split]
                + [str(c.get(f"judge:{j}", 0)) for j in judges]
                + [str(gold_n)]
                + [str(c.get(f"duplicate_flag:{f}", 0)) for f in flags]
                + [str(c.get("duplicate_days_to_close_over_30", 0))]
            )
    out.append(
        table(
            ["repo", "split"]
            + [f"closed by: {j}" for j in judges]
            + ["gold"]
            + flags
            + ["closed >30 days later"],
            rows,
        )
    )

    out.append("### G. Labels\n")
    rows = []
    for repo in REPOS:
        for split in SPLITS:
            c = stats["repos"][repo]["splits"].get(split)
            if not c:
                continue
            n = c["issues"]
            rows.append(
                [
                    repo,
                    split,
                    rate(c["with_gold_label"], n),
                    rate(c["with_label_at_creation"], n),
                    str(stats["repos"][repo]["labels"][split]["distinct"]),
                    str(c["with_human_label_later_removed"]),
                    str(c["label_events_human_after"]),
                    str(c["label_events_bot"]),
                    str(c["label_events_human_5_to_60s"]),
                    str(c["label_events_unknown_actor"]),
                ]
            )
    out.append(
        table(
            [
                "repo",
                "split",
                "issues with a label a person added later",
                "issues with a label at creation",
                "distinct such labels",
                "issues where a person's label was removed again",
                "label events: person, later",
                "bot, later",
                "person, 5-60 s",
                "deleted account",
            ],
            rows,
        )
    )

    out.append("### H. Most common labels a person added after creation (dev + test)\n")
    for repo in REPOS:
        merged: Counter[str] = Counter()
        for split in SPLITS:
            for name, count in stats["repos"][repo]["labels"][split]["top"]:
                merged[name] += count
        top = ", ".join(f"`{name}` {count}" for name, count in merged.most_common(15))
        out.append(f"- **{repo}**: {top}\n")

    out.append("\n### I. Text\n")
    keys = [
        "title_renamed",
        "body_edited",
        "original_body_recovered",
        "original_differs",
        "edited_in_duplicate_line",
        "edited_in_later_reference",
        "eval_edited_without_history",
        "eval_stripped_duplicate_line",
        "eval_stripped_later_reference",
        "corpus_edited_without_history",
        "corpus_stripped_duplicate_line",
        "corpus_stripped_later_reference",
    ]
    rows = [[repo] + [str(stats["repos"][repo]["text"].get(k, 0)) for k in keys] for repo in REPOS]
    out.append(table(["repo"] + keys, rows))
    return "\n".join(out)


def sample(gold: Path) -> str:
    """Five gold duplicates per repository, in the fixed pseudo-random order."""
    rows = []
    index = 0
    for repo in REPOS:
        duplicates = [r for r in load_rows(gold, repo) if r["kind"] == "duplicate"]
        duplicates.sort(key=lambda r: rank_key(repo, r["number"]))
        for row in duplicates[:SAMPLE_PER_REPO]:
            index += 1
            base = f"https://github.com/{repo}/issues/"
            others = [a for a in row["answers"] if a != row.get("target")]
            rows.append(
                [
                    str(index),
                    repo,
                    row["split"],
                    f"[#{row['number']}]({base}{row['number']})",
                    f"[#{row['target']}]({base}{row['target']})",
                    ", ".join(f"[#{a}]({base}{a})" for a in others[:6])
                    + (" …" if len(others) > 6 else ""),
                    ", ".join(f"`{name}`" for name in row["labels"]),
                    ", ".join(row.get("flags", [])),
                ]
            )
    header = [
        "#",
        "repo",
        "split",
        "issue",
        "closed as duplicate of",
        "other earlier issues in the cluster",
        "labels a person added later",
        "flags",
    ]
    return table(header, rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold", type=Path, default=Path("eval") / "gold" / VERSION)
    parser.add_argument("--sample", action="store_true")
    options = parser.parse_args(argv)
    text = sample(options.gold) if options.sample else describe(options.gold)
    sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
