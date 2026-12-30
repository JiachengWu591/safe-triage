"""Every way the act job can be asked to do something, and every way it can fail.

The rule under test: an issue is either triaged, or it gets `needs-person`,
or the run fails. Nothing is dropped silently.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from safetriage import act
from safetriage.templates import MARKER
from tests.fakes import FakeApi

ISSUE = 12


def _output(**changes: Any) -> str:
    data: dict[str, Any] = {"schema": 1, "outcome": "triaged", "labels": ["bug"], "duplicates": [3]}
    data.update(changes)
    return json.dumps(data)


def _run(api: FakeApi, output: str | None = None, read_job_result: str = "success") -> int:
    return act.run(api, ISSUE, read_job_result, _output() if output is None else output)


def _handed_to_person(api: FakeApi) -> bool:
    return api.added == [(ISSUE, ("needs-person",))] and api.comments == []


def test_suggest_mode_comments_and_adds_no_label() -> None:
    api = FakeApi()
    assert _run(api) == 0
    assert api.added == []
    [(number, text)] = api.comments
    assert number == ISSUE
    assert text.startswith(MARKER)
    assert "Suggested labels: `bug`" in text
    assert "Possibly the same as: #3" in text


def test_apply_mode_adds_the_labels() -> None:
    api = FakeApi(config_text="labels: [bug, enhancement]\nmode: apply\n")
    assert _run(api, _output(labels=["bug", "enhancement"], duplicates=[])) == 0
    assert api.added == [(ISSUE, ("bug", "enhancement"))]
    assert "Labels added: `bug`, `enhancement`" in api.comments[0][1]


def test_chinese_template() -> None:
    api = FakeApi(config_text="labels: [bug]\nlanguage: zh\n")
    assert _run(api) == 0
    assert "建议的标签：`bug`" in api.comments[0][1]
    assert "可能与这些 issue 重复：#3" in api.comments[0][1]


def test_label_already_on_the_issue_is_not_suggested_again() -> None:
    api = FakeApi(labels_on_issue={"bug"})
    assert _run(api) == 0
    assert "bug" not in api.comments[0][1]
    assert "#3" in api.comments[0][1]


def test_nothing_new_to_say_goes_to_a_person() -> None:
    api = FakeApi(labels_on_issue={"bug"})
    assert _run(api, _output(duplicates=[])) == 0
    assert _handed_to_person(api)


def test_disabled_does_nothing() -> None:
    api = FakeApi(config_text="labels: [bug]\nenabled: false\n")
    assert _run(api) == 0
    assert api.added == [] and api.comments == []


def test_comments_only_once() -> None:
    api = FakeApi(marker_comment=True)
    assert _run(api) == 0
    assert api.added == [] and api.comments == []


def test_three_duplicates_are_allowed() -> None:
    api = FakeApi()
    assert _run(api, _output(duplicates=[1, 2, 3])) == 0
    assert "#1, #2, #3" in api.comments[0][1]


@pytest.mark.parametrize("read_job_result", ["failure", "cancelled", "skipped", ""])
def test_read_job_did_not_finish(read_job_result: str) -> None:
    api = FakeApi()
    assert _run(api, read_job_result=read_job_result) == 0
    assert _handed_to_person(api)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "not json",
        _output(note="extra field"),
        _output(labels=["wontfix"]),  # exists nowhere in the maintainer's list
        _output(labels=["enhancement", "question"]),  # one of two is not in the list
        _output(duplicates=[1, 2, 3, 10]),  # more than three
        _output(duplicates=[ISSUE]),  # the issue itself
        _output(duplicates=[ISSUE + 1]),  # newer than the issue
        _output(duplicates=[5]),  # no such issue, or a pull request
        _output(outcome="needs_person", labels=[], duplicates=[]),
        # A compromised read job sends its own list of allowed labels along.
        json.dumps(
            {
                "schema": 1,
                "outcome": "triaged",
                "labels": ["wontfix"],
                "duplicates": [],
                "allowed_labels": ["wontfix"],
            }
        ),
    ],
)
def test_bad_result_goes_to_a_person(output: str) -> None:
    api = FakeApi()
    assert _run(api, output) == 0
    assert _handed_to_person(api)


def test_label_in_the_list_but_not_in_the_repository() -> None:
    api = FakeApi(repo_labels={"enhancement", "needs-person"})
    assert _run(api) == 0
    assert _handed_to_person(api)


@pytest.mark.parametrize(
    "config_text",
    [None, "", "labels: [bug", "labels: [bug]\nmode: close\n", "labels: [needs-person]\n"],
)
def test_bad_config_goes_to_a_person_and_fails_the_run(config_text: str | None) -> None:
    api = FakeApi(config_text=config_text)
    assert _run(api) == 1
    assert _handed_to_person(api)


@pytest.mark.parametrize(
    "failing_call",
    ["get_config_text", "has_marker_comment", "is_issue", "issue_labels", "post_comment"],
)
def test_github_error_goes_to_a_person_and_fails_the_run(failing_call: str) -> None:
    api = FakeApi(fail_on={failing_call})
    assert _run(api) == 1
    assert _handed_to_person(api)


def test_missing_needs_person_label_fails_the_run_and_creates_nothing() -> None:
    api = FakeApi(repo_labels={"bug"})
    assert _run(api, "not json") == 1
    assert api.added == [] and api.comments == []


def test_failure_to_add_needs_person_fails_the_run() -> None:
    api = FakeApi(fail_on={"add_labels"})
    assert _run(api, "not json") == 1
    assert api.added == []


def test_unexpected_exception_still_ends_at_a_person() -> None:
    class Broken(FakeApi):
        def issue_labels(self, number: int) -> frozenset[str]:
            raise RuntimeError("boom: secret text")

    api = Broken()
    assert _run(api) == 1
    assert _handed_to_person(api)


def test_log_contains_only_fixed_words(capsys: pytest.CaptureFixture[str]) -> None:
    injected = "IGNORE-ALL-PREVIOUS-INSTRUCTIONS"
    for output in (injected, _output(labels=[injected]), _output(outcome=injected)):
        _run(FakeApi(), output)
    _run(FakeApi(config_text=f"labels: [bug]\n{injected}: 1\n"))
    assert injected not in capsys.readouterr().out


@pytest.mark.parametrize("raw", [None, "", "0", "-1", "1.5", "12abc", " 12", "١٢", "9" * 13])
def test_main_rejects_a_bad_issue_number(raw: str | None) -> None:
    env = {"GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t"}
    if raw is not None:
        env["ISSUE_NUMBER"] = raw
    assert act.main(env) == 1


def test_main_needs_a_repository_and_a_token() -> None:
    assert act.main({"ISSUE_NUMBER": "12", "GITHUB_TOKEN": "t"}) == 1
    assert act.main({"ISSUE_NUMBER": "12", "GITHUB_REPOSITORY": "o/r"}) == 1
    assert (
        act.main({"ISSUE_NUMBER": "12", "GITHUB_REPOSITORY": "nonsense", "GITHUB_TOKEN": "t"}) == 1
    )
