from __future__ import annotations

from pathlib import Path

import pytest

from safetriage.config import Config, ConfigError, parse_config

ROOT = Path(__file__).resolve().parent.parent


def test_defaults() -> None:
    assert parse_config("labels: [bug]") == Config(True, ("bug",), "suggest", "en")


def test_all_keys() -> None:
    text = "enabled: false\nlabels: [bug, 'good first issue']\nmode: apply\nlanguage: zh\n"
    assert parse_config(text) == Config(False, ("bug", "good first issue"), "apply", "zh")


def test_shipped_example_is_valid() -> None:
    text = (ROOT / "examples" / "safe-triage.yml").read_text(encoding="utf-8")
    assert parse_config(text).labels == ("bug", "enhancement", "documentation", "question")


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("", "not_a_mapping"),
        ("- bug", "not_a_mapping"),
        ("labels: [bug", "not_yaml"),
        ("mode: suggest", "labels_missing"),
        ("labels: [bug]\ncolour: red", "unknown_key"),
        ("labels: bug", "bad_labels"),
        ("labels: []", "bad_labels"),
        ("labels: [1]", "bad_label"),
        ("labels: ['']", "bad_label"),
        ("labels: ['a`b']", "bad_label"),
        ('labels: ["a\\nb"]', "bad_label"),
        ("labels: ['" + "x" * 51 + "']", "bad_label"),
        ("labels: [needs-person]", "reserved_label"),
        ("labels: [bug, bug]", "repeated_label"),
        ("labels: [bug]\nenabled: yes please", "bad_enabled"),
        ("labels: [bug]\nmode: close", "bad_mode"),
        ("labels: [bug]\nlanguage: fr", "bad_language"),
        ("labels: [bug]\n# " + "x" * 70000, "too_large"),
        ("labels: [!!python/object/apply:os.system ['true']]", "not_yaml"),
    ],
)
def test_rejects(text: str, code: str) -> None:
    with pytest.raises(ConfigError) as caught:
        parse_config(text)
    assert str(caught.value) == code
