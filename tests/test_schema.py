from __future__ import annotations

import json
from typing import Any

import pytest

from safetriage.schema import ReadResult, ResultError, dump_result, parse_result


def _raw(**changes: Any) -> str:
    data: dict[str, Any] = {"schema": 1, "outcome": "triaged", "labels": ["bug"], "duplicates": [7]}
    data.update(changes)
    return json.dumps(data)


def test_round_trip() -> None:
    result = ReadResult("triaged", ("bug", "enhancement"), (3, 1))
    assert parse_result(dump_result(result)) == result


def test_needs_person_round_trip() -> None:
    result = ReadResult("needs_person", (), ())
    assert parse_result(dump_result(result)) == result


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("", "not_json"),
        ("not json", "not_json"),
        ("[]", "not_an_object"),
        ('"triaged"', "not_an_object"),
        (json.dumps({"schema": 1, "outcome": "triaged", "labels": ["bug"]}), "wrong_keys"),
        (_raw(note="hello"), "wrong_keys"),
        (_raw(schema=2), "wrong_schema_version"),
        (_raw(schema=True), "wrong_schema_version"),
        (_raw(schema="1"), "wrong_schema_version"),
        (_raw(outcome="close"), "bad_outcome"),
        (_raw(outcome=None), "bad_outcome"),
        (_raw(labels="bug"), "bad_labels"),
        (_raw(labels=[1]), "bad_labels"),
        (_raw(labels=[""]), "bad_labels"),
        (_raw(labels=["x" * 51]), "bad_labels"),
        (_raw(labels=["bug", "bug"]), "repeated_label"),
        (_raw(duplicates="7"), "bad_duplicates"),
        (_raw(duplicates=["7"]), "bad_duplicates"),
        (_raw(duplicates=[7.0]), "bad_duplicates"),
        (_raw(duplicates=[True]), "bad_duplicates"),
        (_raw(duplicates=[0]), "bad_duplicates"),
        (_raw(duplicates=[-3]), "bad_duplicates"),
        (_raw(duplicates=[1, 2, 3, 4]), "too_many_duplicates"),
        (_raw(duplicates=[2, 2]), "repeated_duplicate"),
        (_raw(outcome="needs_person"), "needs_person_with_content"),
        (_raw(labels=[], duplicates=[]), "triaged_without_content"),
        (
            '{"schema":1,"schema":1,"outcome":"triaged","labels":["bug"],"duplicates":[]}',
            "repeated_key",
        ),
        (_raw(labels=["x" * 40] * 200), "too_large"),
    ],
)
def test_rejects(raw: str, code: str) -> None:
    with pytest.raises(ResultError) as caught:
        parse_result(raw)
    assert str(caught.value) == code


def test_error_never_quotes_the_input() -> None:
    secret = "IGNORE-PREVIOUS-INSTRUCTIONS"
    for raw in (secret, _raw(outcome=secret), _raw(labels=[secret, secret]), _raw(**{secret: 1})):
        with pytest.raises(ResultError) as caught:
            parse_result(raw)
        assert secret not in str(caught.value)


def test_deeply_nested_input_is_rejected_not_crashed() -> None:
    with pytest.raises(ResultError):
        parse_result("[" * 3000)
