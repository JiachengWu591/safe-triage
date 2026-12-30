"""The backtest sets are frozen: these fingerprints change only by a recorded decision.

If a test here fails, the files under eval/gold/v1/ are no longer the ones
described in docs/reports/P1.md. Do not update the fingerprints to make it
pass: a new set gets a new version directory and a new entry in docs/DECISIONS.md.

What this checks: the committed files, byte for byte, and that they contain
only numbers, verdicts, label names and flags. What it cannot check: whether
the verdicts are right. That is the hand check in docs/reports/P1.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from eval.build_set import KINDS, REPOS, VERSION, rank_key

GOLD = Path(__file__).resolve().parent.parent / "eval" / "gold" / VERSION

# file name -> (rows, SHA-256)
FROZEN: dict[str, tuple[int, str]] = {
    "1Panel-dev__1Panel.jsonl": (
        3157,
        "ed854bf3beeb1e8521fc473c6d380426d70a6cf203d83072d8907ea9679f8571",
    ),
    "astral-sh__uv.jsonl": (
        4917,
        "5bc47eb6f443e29e4880c2b1c80f7a1bdc08b0ca04f4d43568924fd8bbad5712",
    ),
    "clash-verge-rev__clash-verge-rev.jsonl": (
        4139,
        "bd99c7d08443379c2f4367a3de60bba018a2409c3026bd830f34757a7c8e954c",
    ),
    "flutter__flutter.jsonl": (
        15506,
        "6a484198e0994039c139f3143434ace47778d40cd6f7b070689bf51d968e2975",
    ),
    "godotengine__godot.jsonl": (
        10586,
        "2d901a49a45df6478e4a1d630b433ac82ead798cd6d8ab6479fad832f839b384",
    ),
    "ollama__ollama.jsonl": (
        6455,
        "0d1437e89afb873cd49117d1d40cd5e79431295faabb5509c77a6480da7e6a8a",
    ),
}

ALLOWED_KEYS = {
    "number",
    "split",
    "rank",
    "kind",
    "target",
    "answers",
    "labels",
    "at_creation",
    "flags",
}
ALLOWED_FLAGS = {
    "target_later",
    "bot_hint",
    "closed_by_author",
    "human_via_bot",
    "closer_unknown",
    "bot_author",
}
MAX_LABEL_LENGTH = 50  # GitHub's own limit for a label name


def file_name(repo: str) -> str:
    return repo.replace("/", "__") + ".jsonl"


def rows_of(repo: str) -> list[dict[str, Any]]:
    with (GOLD / file_name(repo)).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_every_repository_has_a_frozen_file() -> None:
    assert set(FROZEN) == {file_name(repo) for repo in REPOS}
    on_disk = {path.name for path in GOLD.glob("*.jsonl")}
    assert on_disk == set(FROZEN)


@pytest.mark.parametrize("repo", sorted(REPOS))
def test_fingerprint(repo: str) -> None:
    name = file_name(repo)
    data = (GOLD / name).read_bytes()
    assert b"\r" not in data
    expected_rows, expected_hash = FROZEN[name]
    assert data.count(b"\n") == expected_rows
    assert hashlib.sha256(data).hexdigest() == expected_hash


def test_stats_file_names_the_same_fingerprints() -> None:
    stats = json.loads((GOLD / "STATS.json").read_text(encoding="utf-8"))
    assert stats["sha256"] == {name: digest for name, (_, digest) in FROZEN.items()}


@pytest.mark.parametrize("repo", sorted(REPOS))
def test_rows_hold_only_numbers_verdicts_and_label_names(repo: str) -> None:
    rows = rows_of(repo)
    numbers = [row["number"] for row in rows]
    assert numbers == sorted(set(numbers))
    for row in rows:
        assert set(row) <= ALLOWED_KEYS
        assert isinstance(row["number"], int) and isinstance(row["rank"], int)
        assert row["split"] in {"dev", "test"}
        assert row["kind"] in KINDS
        assert set(row.get("flags", [])) <= ALLOWED_FLAGS
        for name in row["labels"] + row["at_creation"]:
            assert isinstance(name, str) and 0 < len(name) <= MAX_LABEL_LENGTH
        assert row["labels"] == sorted(row["labels"])
        assert not set(row["labels"]) & set(row["at_creation"])


@pytest.mark.parametrize("repo", sorted(REPOS))
def test_answers_are_earlier_issues(repo: str) -> None:
    for row in rows_of(repo):
        answers = row.get("answers", [])
        if row["kind"] in {"duplicate", "canonical_with_earlier"}:
            assert answers and answers == sorted(set(answers))
            assert all(isinstance(a, int) and 0 < a < row["number"] for a in answers)
        else:
            assert not answers
        if row["kind"] == "duplicate":
            assert isinstance(row["target"], int) and row["target"] != row["number"]
            if "target_later" not in row.get("flags", []):
                assert row["target"] in answers


@pytest.mark.parametrize("repo", sorted(REPOS))
def test_split_and_rank(repo: str) -> None:
    rows = rows_of(repo)
    if REPOS[repo]:
        assert {row["split"] for row in rows} == {"test"}
    else:
        dev = [row["number"] for row in rows if row["split"] == "dev"]
        test = [row["number"] for row in rows if row["split"] == "test"]
        assert dev and test
    for split in ("dev", "test"):
        members = [row for row in rows if row["split"] == split]
        members.sort(key=lambda row: rank_key(repo, row["number"]))
        assert [row["rank"] for row in members] == list(range(1, len(members) + 1))
