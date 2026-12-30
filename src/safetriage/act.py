"""The act job: plain code with write access, no model, and no issue text.

It is handed a few fixed choices by the read job and treats them as hostile.
It loads the maintainer's configuration itself, checks every value against it
and against the repository, then adds labels and posts one comment built from
a fixed template.

Whatever goes wrong, the issue gets the `needs-person` label. If even that
cannot be added, the run fails. Nothing is skipped silently.

This module does not read the event file and never asks GitHub for the title
or body of an issue. tests/test_structure.py checks both.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

from safetriage.config import CONFIG_PATH, NEEDS_PERSON_LABEL, Config, ConfigError, parse_config
from safetriage.github import Api, GitHubError, HttpApi
from safetriage.schema import ReadResult, ResultError, parse_result
from safetriage.templates import MARKER, render_comment

EXIT_OK = 0
EXIT_FAILED = 1


class HandOff(Exception):
    """This issue goes to a person. `code` is a fixed word, safe to log."""

    def __init__(self, code: str, fail_run: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.fail_run = fail_run


def _log(message: str) -> None:
    # Only fixed words, numbers and label names from the maintainer's own list
    # are ever printed. The log of a public repository is public.
    print(f"safe-triage: {message}", flush=True)


def _parse_issue_number(raw: str | None) -> int:
    if raw is None or not raw.isascii() or not raw.isdigit() or len(raw) > 12:
        raise ValueError("bad issue number")
    number = int(raw)
    if number < 1:
        raise ValueError("bad issue number")
    return number


def _load_config(api: Api) -> Config:
    try:
        text = api.get_config_text(CONFIG_PATH)
    except GitHubError as error:
        raise HandOff(f"config_unreadable:{error}", fail_run=True) from None
    if text is None:
        raise HandOff("config_missing", fail_run=True)
    try:
        return parse_config(text)
    except ConfigError as error:
        raise HandOff(f"config_invalid:{error}", fail_run=True) from None


def _checked_result(
    api: Api, config: Config, issue_number: int, read_job_result: str, read_output: str
) -> ReadResult:
    if read_job_result != "success":
        raise HandOff("read_job_did_not_succeed")
    try:
        result = parse_result(read_output)
    except ResultError as error:
        raise HandOff(f"result_invalid:{error}") from None
    if result.outcome == "needs_person":
        raise HandOff("read_job_asked_for_a_person")

    allowed = frozenset(config.labels)
    for label in result.labels:
        if label not in allowed:
            raise HandOff("label_not_in_list")
    for label in result.labels:
        if not api.label_exists(label):
            raise HandOff("label_not_in_repository")
    for number in result.duplicates:
        if number >= issue_number:
            raise HandOff("duplicate_not_older")
    for number in result.duplicates:
        if not api.is_issue(number):
            raise HandOff("duplicate_not_an_issue")
    return result


def _triage(api: Api, config: Config, issue_number: int, result: ReadResult) -> None:
    already_there = api.issue_labels(issue_number)
    labels = [label for label in result.labels if label not in already_there]
    if not labels and not result.duplicates:
        # Every suggested label is already on the issue: nothing new to say.
        raise HandOff("nothing_new_to_say")
    if config.mode == "apply" and labels:
        api.add_labels(issue_number, labels)
    api.post_comment(
        issue_number, render_comment(config.language, config.mode, labels, result.duplicates)
    )
    _log(f"issue {issue_number}: triaged, labels={len(labels)} duplicates={len(result.duplicates)}")


def _hand_to_person(api: Api, issue_number: int) -> None:
    # Adding a label that does not exist would create it. We do not create
    # labels in somebody's repository, so a missing `needs-person` fails the run.
    if not api.label_exists(NEEDS_PERSON_LABEL):
        raise GitHubError("needs_person_label_missing")
    api.add_labels(issue_number, [NEEDS_PERSON_LABEL])


def run(api: Api, issue_number: int, read_job_result: str, read_output: str) -> int:
    """Handle one issue. Returns the process exit code."""
    try:
        config = _load_config(api)
        if not config.enabled:
            _log(f"issue {issue_number}: disabled in the configuration, nothing done")
            return EXIT_OK
        if api.has_marker_comment(issue_number, MARKER):
            _log(f"issue {issue_number}: already commented, nothing done")
            return EXIT_OK
        result = _checked_result(api, config, issue_number, read_job_result, read_output)
        _triage(api, config, issue_number, result)
        return EXIT_OK
    except HandOff as hand_off:
        reason, fail_run = hand_off.code, hand_off.fail_run
    except GitHubError as error:
        reason, fail_run = f"github:{error}", True
    except Exception as error:
        # The class name only: an exception message could quote its input.
        reason, fail_run = f"unexpected:{type(error).__name__}", True

    try:
        _hand_to_person(api, issue_number)
    except Exception as error:
        detail = str(error) if isinstance(error, GitHubError) else type(error).__name__
        _log(f"issue {issue_number}: {reason}; could not add {NEEDS_PERSON_LABEL} ({detail})")
        return EXIT_FAILED
    _log(f"issue {issue_number}: {reason}; added {NEEDS_PERSON_LABEL}")
    return EXIT_FAILED if fail_run else EXIT_OK


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    try:
        issue_number = _parse_issue_number(env.get("ISSUE_NUMBER"))
        api = HttpApi(
            repository=env["GITHUB_REPOSITORY"],
            token=env["GITHUB_TOKEN"],
            api_url=env.get("GITHUB_API_URL", "https://api.github.com"),
            graphql_url=env.get("GITHUB_GRAPHQL_URL", "https://api.github.com/graphql"),
        )
    except (KeyError, ValueError, GitHubError):
        # Without a repository, a token and an issue number there is nothing to
        # label, so the only trace left is a failed run.
        _log("cannot start: the environment is incomplete")
        return EXIT_FAILED
    return run(
        api,
        issue_number,
        read_job_result=env.get("READ_JOB_RESULT", ""),
        read_output=env.get("READ_OUTPUT", ""),
    )


if __name__ == "__main__":
    sys.exit(main())
