"""The only data that crosses from the read job to the act job.

The act job treats this as hostile input: the read job runs a model on text
that anybody can write, so everything here is checked as if an attacker had
typed it. Anything unexpected is an error, never a best-effort guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

SCHEMA_VERSION = 1
MAX_RAW_BYTES = 4096
MAX_DUPLICATES = 3
MAX_LABEL_LENGTH = 50  # GitHub's own limit on label names

Outcome = Literal["triaged", "needs_person"]
_OUTCOMES: frozenset[str] = frozenset({"triaged", "needs_person"})
_KEYS: frozenset[str] = frozenset({"schema", "outcome", "labels", "duplicates"})


class ResultError(ValueError):
    """The read job's output is not acceptable.

    The message is one of a fixed set of codes. It never contains any part of
    the rejected input, so it is safe to print in a public log.
    """


@dataclass(frozen=True)
class ReadResult:
    outcome: Outcome
    labels: tuple[str, ...]
    duplicates: tuple[int, ...]


def _reject_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ResultError("repeated_key")
        seen[key] = value
    return seen


def parse_result(raw: str) -> ReadResult:
    """Parse and validate the read job's output. Raises ResultError on any deviation."""
    if len(raw.encode("utf-8", errors="replace")) > MAX_RAW_BYTES:
        raise ResultError("too_large")
    try:
        data = json.loads(raw, object_pairs_hook=_reject_repeated_keys)
    except ResultError:
        raise
    except (ValueError, RecursionError):
        raise ResultError("not_json") from None

    if not isinstance(data, dict):
        raise ResultError("not_an_object")
    if set(data) != _KEYS:
        raise ResultError("wrong_keys")

    # `True == 1` in Python, so the type is checked before the value.
    if type(data["schema"]) is not int or data["schema"] != SCHEMA_VERSION:
        raise ResultError("wrong_schema_version")

    outcome = data["outcome"]
    if not isinstance(outcome, str) or outcome not in _OUTCOMES:
        raise ResultError("bad_outcome")

    labels = data["labels"]
    if not isinstance(labels, list):
        raise ResultError("bad_labels")
    for label in labels:
        if not isinstance(label, str) or not label or len(label) > MAX_LABEL_LENGTH:
            raise ResultError("bad_labels")
    if len(set(labels)) != len(labels):
        raise ResultError("repeated_label")

    duplicates = data["duplicates"]
    if not isinstance(duplicates, list):
        raise ResultError("bad_duplicates")
    for number in duplicates:
        if type(number) is not int or number < 1:
            raise ResultError("bad_duplicates")
    if len(duplicates) > MAX_DUPLICATES:
        raise ResultError("too_many_duplicates")
    if len(set(duplicates)) != len(duplicates):
        raise ResultError("repeated_duplicate")

    if outcome == "needs_person" and (labels or duplicates):
        raise ResultError("needs_person_with_content")
    if outcome == "triaged" and not labels and not duplicates:
        raise ResultError("triaged_without_content")

    return ReadResult(
        outcome="triaged" if outcome == "triaged" else "needs_person",
        labels=tuple(labels),
        duplicates=tuple(duplicates),
    )


def dump_result(result: ReadResult) -> str:
    """Serialise a result the way the read job hands it over."""
    return json.dumps(
        {
            "schema": SCHEMA_VERSION,
            "outcome": result.outcome,
            "labels": list(result.labels),
            "duplicates": list(result.duplicates),
        },
        separators=(",", ":"),
    )
