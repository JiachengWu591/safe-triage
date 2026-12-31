"""Load the frozen set and the local text, with the test split locked by default.

P2 may only look at dev (docs/DECISIONS.md, IMPLEMENTATION_PROMPTS.md). Every
script goes through this module, so reading test takes an explicit argument
that is easy to find in a review.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

GOLD = Path("eval") / "gold" / "v1"
LABELS_FILE = Path("eval") / "labels.json"

DEV_REPOS: tuple[str, ...] = (
    "astral-sh/uv",
    "ollama/ollama",
    "godotengine/godot",
    "clash-verge-rev/clash-verge-rev",
    "flutter/flutter",
)

DEVICE_LAB_LABELS = frozenset({"team-infra", "infra: device lab"})
TOOL_CRASH_PREFIX = "[tool_crash]"


class TestSplitLocked(RuntimeError):
    """Something asked for test rows without saying so."""

    __test__ = False  # the name starts with "Test"; it is not a test class


@dataclass(frozen=True)
class Row:
    repo: str
    number: int
    split: str
    rank: int
    kind: str
    answers: frozenset[int] = frozenset()
    labels: tuple[str, ...] = ()
    at_creation: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def device_lab(self) -> bool:
        return set(self.at_creation) >= DEVICE_LAB_LABELS


@dataclass
class Corpus:
    """The issues of one repository in ascending number order, as they read when created."""

    repo: str
    numbers: list[int] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    bodies: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.position = {number: i for i, number in enumerate(self.numbers)}

    def is_tool_crash(self, number: int) -> bool:
        return self.titles[self.position[number]].startswith(TOOL_CRASH_PREFIX)


def file_name(repo: str) -> str:
    return repo.replace("/", "__") + ".jsonl"


def parse_rows(repo: str, lines: Iterable[str], split: str) -> Iterator[Row]:
    for line in lines:
        data = json.loads(line)
        if data["split"] != split:
            continue
        yield Row(
            repo=repo,
            number=data["number"],
            split=data["split"],
            rank=data["rank"],
            kind=data["kind"],
            answers=frozenset(data.get("answers", ())),
            labels=tuple(data["labels"]),
            at_creation=tuple(data["at_creation"]),
            flags=tuple(data.get("flags", ())),
        )


def load_rows(repo: str, split: str = "dev", *, unlock_test: bool = False) -> list[Row]:
    """The rows of one split in rank order."""
    if split != "dev" and not unlock_test:
        raise TestSplitLocked(f"{split} is locked; P2 only reads dev")
    with (GOLD / file_name(repo)).open(encoding="utf-8") as handle:
        return sorted(parse_rows(repo, handle, split), key=lambda r: r.rank)


def load_corpus(repo: str, last_number: int, data: Path = Path("data")) -> Corpus:
    """Every issue numbered up to `last_number`.

    Callers pass the highest dev number, so no text newer than dev is loaded.
    """
    numbers: list[int] = []
    created: list[str] = []
    titles: list[str] = []
    bodies: list[str] = []
    previous = 0
    with (data / "clean" / file_name(repo)).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            number = int(row["number"])
            if number <= previous:
                raise ValueError("the clean file is not in ascending number order")
            previous = number
            if number > last_number:
                break
            numbers.append(number)
            created.append(row["created_at"])
            titles.append(row["title"])
            bodies.append(row["body"])
    return Corpus(repo, numbers, created, titles, bodies)


def load_allowlist(repo: str) -> tuple[str, ...]:
    data = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    return tuple(data["repos"][repo])
