"""The GitHub calls the act job makes, and nothing else.

None of these calls asks GitHub for an issue's title or body. Existence and
labels are read through GraphQL queries that name exactly the fields wanted,
so the text of an issue is never in a response this module receives.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Protocol

TIMEOUT_SECONDS = 20
MAX_COMMENT_PAGES = 5
_BOT_LOGIN = "github-actions[bot]"

_ISSUE_EXISTS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { issue(number: $number) { number } }
}
"""

_ISSUE_LABELS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) { labels(first: 100) { nodes { name } } }
  }
}
"""


class GitHubError(Exception):
    """A GitHub call failed. Carries a status code at most, never a response body."""

    def __init__(self, code: str, status: int | None = None) -> None:
        super().__init__(code if status is None else f"{code}:{status}")
        self.code = code
        self.status = status


class Api(Protocol):
    """What the act job needs from GitHub."""

    def get_config_text(self, path: str) -> str | None: ...
    def label_exists(self, name: str) -> bool: ...
    def is_issue(self, number: int) -> bool: ...
    def issue_labels(self, number: int) -> frozenset[str]: ...
    def has_marker_comment(self, number: int, marker: str) -> bool: ...
    def add_labels(self, number: int, names: Sequence[str]) -> None: ...
    def post_comment(self, number: int, text: str) -> None: ...


# (method, url, headers, data) -> (status, response bytes)
Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes]]


def _urllib_transport(
    method: str, url: str, headers: dict[str, str], data: bytes | None
) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise GitHubError("insecure_url")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (urllib.error.URLError, TimeoutError, OSError):
        raise GitHubError("network") from None


class HttpApi:
    """Talks to GitHub with the workflow's token."""

    def __init__(
        self,
        repository: str,
        token: str,
        api_url: str = "https://api.github.com",
        graphql_url: str = "https://api.github.com/graphql",
        transport: Transport = _urllib_transport,
    ) -> None:
        owner, sep, name = repository.partition("/")
        if not sep or not owner or not name or "/" in name:
            raise GitHubError("bad_repository")
        self._owner = owner
        self._name = name
        self._token = token
        self._api_url = api_url.rstrip("/")
        self._graphql_url = graphql_url
        self._transport = transport

    def _headers(self, accept: str) -> dict[str, str]:
        return {
            "Accept": accept,
            "Authorization": f"Bearer {self._token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "safe-triage",
        }

    def _rest(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        accept: str = "application/vnd.github+json",
    ) -> tuple[int, bytes]:
        url = f"{self._api_url}/repos/{self._owner}/{self._name}{path}"
        headers = self._headers(accept)
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        return self._transport(method, url, headers, data)

    def _graphql(self, query: str, number: int) -> dict[str, Any]:
        variables = {"owner": self._owner, "name": self._name, "number": number}
        data = json.dumps({"query": query, "variables": variables}).encode("utf-8")
        headers = self._headers("application/json")
        headers["Content-Type"] = "application/json"
        status, raw = self._transport("POST", self._graphql_url, headers, data)
        if status != 200:
            raise GitHubError("graphql_status", status)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise GitHubError("graphql_not_json") from None
        if not isinstance(parsed, dict):
            raise GitHubError("graphql_shape")
        errors = parsed.get("errors")
        # "No such issue" is an answer, not a failure. Any other error is a failure.
        if errors and (
            not isinstance(errors, list)
            or any(not isinstance(e, dict) or e.get("type") != "NOT_FOUND" for e in errors)
        ):
            raise GitHubError("graphql_error")
        repository = (parsed.get("data") or {}).get("repository")
        if not isinstance(repository, dict):
            raise GitHubError("graphql_shape")
        return repository

    def get_config_text(self, path: str) -> str | None:
        quoted = urllib.parse.quote(path, safe="/")
        status, raw = self._rest(
            "GET", f"/contents/{quoted}", accept="application/vnd.github.raw+json"
        )
        if status == 404:
            return None
        if status != 200:
            raise GitHubError("config_status", status)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise GitHubError("config_not_utf8") from None

    def label_exists(self, name: str) -> bool:
        status, _ = self._rest("GET", f"/labels/{urllib.parse.quote(name, safe='')}")
        if status == 200:
            return True
        if status == 404:
            return False
        raise GitHubError("label_status", status)

    def is_issue(self, number: int) -> bool:
        # GraphQL's `issue(number:)` is null for a pull request and for a number
        # that does not exist, which is exactly the distinction needed.
        repository = self._graphql(_ISSUE_EXISTS_QUERY, number)
        return isinstance(repository.get("issue"), dict)

    def issue_labels(self, number: int) -> frozenset[str]:
        issue = self._graphql(_ISSUE_LABELS_QUERY, number).get("issue")
        if not isinstance(issue, dict):
            raise GitHubError("issue_missing")
        try:
            nodes = issue["labels"]["nodes"]
            return frozenset(str(node["name"]) for node in nodes)
        except (KeyError, TypeError):
            raise GitHubError("graphql_shape") from None

    def has_marker_comment(self, number: int, marker: str) -> bool:
        for page in range(1, MAX_COMMENT_PAGES + 1):
            status, raw = self._rest("GET", f"/issues/{number}/comments?per_page=100&page={page}")
            if status != 200:
                raise GitHubError("comments_status", status)
            try:
                comments = json.loads(raw)
            except ValueError:
                raise GitHubError("comments_not_json") from None
            if not isinstance(comments, list):
                raise GitHubError("comments_shape")
            for comment in comments:
                if not isinstance(comment, dict):
                    raise GitHubError("comments_shape")
                user = comment.get("user")
                login = user.get("login") if isinstance(user, dict) else None
                text = comment.get("body")
                if login == _BOT_LOGIN and isinstance(text, str) and text.startswith(marker):
                    return True
            if len(comments) < 100:
                return False
        # More comments than we are willing to page through on a new issue.
        raise GitHubError("too_many_comments")

    def add_labels(self, number: int, names: Sequence[str]) -> None:
        status, _ = self._rest("POST", f"/issues/{number}/labels", {"labels": list(names)})
        if status != 200:
            raise GitHubError("add_labels_status", status)

    def post_comment(self, number: int, text: str) -> None:
        status, _ = self._rest("POST", f"/issues/{number}/comments", {"body": text})
        if status != 201:
            raise GitHubError("post_comment_status", status)
