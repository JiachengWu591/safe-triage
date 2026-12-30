"""The maintainer's configuration, `.github/safe-triage.yml` on the default branch.

The act job loads this itself. It never accepts a label list, or any other
setting, from the read job.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import yaml

CONFIG_PATH = ".github/safe-triage.yml"
NEEDS_PERSON_LABEL = "needs-person"
MAX_CONFIG_BYTES = 64 * 1024
MAX_LABEL_LENGTH = 50

Mode = Literal["suggest", "apply"]
Language = Literal["en", "zh"]

_KEYS: frozenset[str] = frozenset({"enabled", "labels", "mode", "language"})


class ConfigError(ValueError):
    """The configuration is missing or not acceptable. The message is a fixed code."""


@dataclass(frozen=True)
class Config:
    enabled: bool
    labels: tuple[str, ...]
    mode: Mode
    language: Language


def _check_label(name: object) -> str:
    if not isinstance(name, str) or not name or len(name) > MAX_LABEL_LENGTH:
        raise ConfigError("bad_label")
    # Label names are put into the comment inside backticks. A backtick or a
    # control character in the name could break out of that.
    if "`" in name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise ConfigError("bad_label")
    if name == NEEDS_PERSON_LABEL:
        raise ConfigError("reserved_label")
    return name


def parse_config(text: str) -> Config:
    if len(text.encode("utf-8", errors="replace")) > MAX_CONFIG_BYTES:
        raise ConfigError("too_large")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ConfigError("not_yaml") from None
    if not isinstance(data, dict):
        raise ConfigError("not_a_mapping")
    if not set(data) <= _KEYS:
        raise ConfigError("unknown_key")
    if "labels" not in data:
        raise ConfigError("labels_missing")

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("bad_enabled")

    raw_labels = data["labels"]
    if not isinstance(raw_labels, list) or not raw_labels:
        raise ConfigError("bad_labels")
    labels = tuple(_check_label(name) for name in raw_labels)
    if len(set(labels)) != len(labels):
        raise ConfigError("repeated_label")

    mode = data.get("mode", "suggest")
    if mode == "suggest":
        checked_mode: Mode = "suggest"
    elif mode == "apply":
        checked_mode = "apply"
    else:
        raise ConfigError("bad_mode")

    language = data.get("language", "en")
    if language == "en":
        checked_language: Language = "en"
    elif language == "zh":
        checked_language = "zh"
    else:
        raise ConfigError("bad_language")

    return Config(enabled=enabled, labels=labels, mode=checked_mode, language=checked_language)
