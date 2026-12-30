"""An in-memory stand-in for GitHub. Tests never touch the network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from safetriage.github import GitHubError

DEFAULT_CONFIG = """\
labels: [bug, enhancement]
mode: suggest
language: en
"""


@dataclass
class FakeApi:
    config_text: str | None = DEFAULT_CONFIG
    repo_labels: set[str] = field(default_factory=lambda: {"bug", "enhancement", "needs-person"})
    issues: set[int] = field(default_factory=lambda: {1, 2, 3, 10})
    labels_on_issue: set[str] = field(default_factory=set)
    marker_comment: bool = False
    fail_on: set[str] = field(default_factory=set)

    added: list[tuple[int, tuple[str, ...]]] = field(default_factory=list)
    comments: list[tuple[int, str]] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail_on:
            raise GitHubError(f"{name}_status", 500)

    def get_config_text(self, path: str) -> str | None:
        self._call("get_config_text")
        return self.config_text

    def label_exists(self, name: str) -> bool:
        self._call("label_exists")
        return name in self.repo_labels

    def is_issue(self, number: int) -> bool:
        self._call("is_issue")
        return number in self.issues

    def issue_labels(self, number: int) -> frozenset[str]:
        self._call("issue_labels")
        return frozenset(self.labels_on_issue)

    def has_marker_comment(self, number: int, marker: str) -> bool:
        self._call("has_marker_comment")
        return self.marker_comment

    def add_labels(self, number: int, names: Sequence[str]) -> None:
        self._call("add_labels")
        self.added.append((number, tuple(names)))

    def post_comment(self, number: int, text: str) -> None:
        self._call("post_comment")
        self.comments.append((number, text))
