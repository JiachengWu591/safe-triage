"""The HTTP layer, against a recorded transport. No network."""

from __future__ import annotations

import json
from typing import Any

import pytest

from safetriage.github import GitHubError, HttpApi

Reply = tuple[int, bytes]


class Recorder:
    """Answers requests from a script and remembers what was asked."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def __call__(self, method: str, url: str, headers: dict[str, str], data: bytes | None) -> Reply:
        self.requests.append((method, url, headers, data))
        return self.replies.pop(0)


def _api(*replies: Reply) -> tuple[HttpApi, Recorder]:
    recorder = Recorder(list(replies))
    return HttpApi("octo/repo", "token-value", transport=recorder), recorder


def _json(value: Any) -> bytes:
    return json.dumps(value).encode("utf-8")


def _graphql(issue: Any, errors: Any = None) -> Reply:
    reply: dict[str, Any] = {"data": {"repository": {"issue": issue}}}
    if errors is not None:
        reply["errors"] = errors
    return 200, _json(reply)


@pytest.mark.parametrize("repository", ["", "octo", "/repo", "octo/", "octo/repo/extra"])
def test_bad_repository_name(repository: str) -> None:
    with pytest.raises(GitHubError):
        HttpApi(repository, "t")


def test_config_is_read_from_the_contents_api() -> None:
    api, recorder = _api((200, b"labels: [bug]\n"))
    assert api.get_config_text(".github/safe-triage.yml") == "labels: [bug]\n"
    method, url, headers, _ = recorder.requests[0]
    assert method == "GET"
    assert url == "https://api.github.com/repos/octo/repo/contents/.github/safe-triage.yml"
    assert headers["Accept"] == "application/vnd.github.raw+json"
    assert headers["Authorization"] == "Bearer token-value"


def test_missing_config_is_none_and_other_failures_raise() -> None:
    api, _ = _api((404, b""), (500, b""), (200, b"\xff\xfe"))
    assert api.get_config_text("x") is None
    with pytest.raises(GitHubError):
        api.get_config_text("x")
    with pytest.raises(GitHubError):
        api.get_config_text("x")


def test_label_exists_quotes_the_name() -> None:
    api, recorder = _api((200, b"{}"), (404, b""), (403, b""))
    assert api.label_exists("good first issue/a?b") is True
    assert api.label_exists("nope") is False
    with pytest.raises(GitHubError):
        api.label_exists("bug")
    assert recorder.requests[0][1].endswith("/labels/good%20first%20issue%2Fa%3Fb")


def test_is_issue() -> None:
    not_found = [{"type": "NOT_FOUND", "path": ["repository", "issue"]}]
    api, recorder = _api(_graphql({"number": 3}), _graphql(None, not_found), _graphql(None))
    assert api.is_issue(3) is True
    assert api.is_issue(4) is False
    assert api.is_issue(5) is False
    sent = json.loads(recorder.requests[0][3] or b"")
    assert sent["variables"] == {"owner": "octo", "name": "repo", "number": 3}


@pytest.mark.parametrize(
    "reply",
    [
        (500, b""),
        (200, b"not json"),
        (200, b"[]"),
        (200, _json({"data": None})),
        (200, _json({"data": {"repository": None}})),
        _graphql(None, [{"type": "FORBIDDEN"}]),
        _graphql({"number": 3}, [{"type": "NOT_FOUND"}, {"type": "RATE_LIMITED"}]),
    ],
)
def test_graphql_failures_raise(reply: Reply) -> None:
    api, _ = _api(reply)
    with pytest.raises(GitHubError):
        api.is_issue(3)


def test_issue_labels() -> None:
    api, _ = _api(
        _graphql({"labels": {"nodes": [{"name": "bug"}, {"name": "ui"}]}}),
        _graphql(None),
        _graphql({"labels": None}),
    )
    assert api.issue_labels(12) == frozenset({"bug", "ui"})
    with pytest.raises(GitHubError):
        api.issue_labels(12)
    with pytest.raises(GitHubError):
        api.issue_labels(12)


def test_marker_comment_must_be_ours() -> None:
    comments = [
        {"user": {"login": "someone"}, "body": "<!-- safe-triage --> copied by a person"},
        {"user": {"login": "github-actions[bot]"}, "body": "something else"},
        {"user": None, "body": None},
    ]
    api, _ = _api((200, _json(comments)))
    assert api.has_marker_comment(12, "<!-- safe-triage -->") is False

    comments.append({"user": {"login": "github-actions[bot]"}, "body": "<!-- safe-triage -->\nhi"})
    api, _ = _api((200, _json(comments)))
    assert api.has_marker_comment(12, "<!-- safe-triage -->") is True


def test_marker_comment_pages_and_gives_up() -> None:
    full_page = (200, _json([{"user": {"login": "x"}, "body": "y"}] * 100))
    api, recorder = _api(full_page, (200, _json([])))
    assert api.has_marker_comment(12, "m") is False
    assert recorder.requests[1][1].endswith("/issues/12/comments?per_page=100&page=2")

    api, _ = _api(*[full_page] * 5)
    with pytest.raises(GitHubError):
        api.has_marker_comment(12, "m")

    for bad in ((500, b""), (200, b"nope"), (200, b"{}"), (200, _json(["x"]))):
        api, _ = _api(bad)
        with pytest.raises(GitHubError):
            api.has_marker_comment(12, "m")


def test_writes() -> None:
    api, recorder = _api((200, b"[]"), (201, b"{}"), (422, b""), (403, b""))
    api.add_labels(12, ["bug", "ui"])
    api.post_comment(12, "hello")
    with pytest.raises(GitHubError):
        api.add_labels(12, ["bug"])
    with pytest.raises(GitHubError):
        api.post_comment(12, "hello")

    method, url, _, data = recorder.requests[0]
    assert (method, url) == ("POST", "https://api.github.com/repos/octo/repo/issues/12/labels")
    assert json.loads(data or b"") == {"labels": ["bug", "ui"]}
    method, url, _, data = recorder.requests[1]
    assert (method, url) == ("POST", "https://api.github.com/repos/octo/repo/issues/12/comments")
    assert json.loads(data or b"") == {"body": "hello"}


def test_errors_carry_no_response_text() -> None:
    api, _ = _api((500, b"SECRET-RESPONSE-TEXT"))
    with pytest.raises(GitHubError) as caught:
        api.add_labels(12, ["bug"])
    assert "SECRET" not in str(caught.value)
    assert caught.value.status == 500
