"""Structural guarantees: properties of the workflow files and of the act job's code.

What these tests can show: the files in this repository say what the design
requires (permissions, pinned actions, no issue text in expressions, no cache
writes), and the act job's code names neither the event file nor an issue's
title or body.

What they cannot show: that GitHub enforces the permissions as written, or
that code reaches the text by a route these patterns do not look for. The
first is checked by real runs in a test repository; the second by review.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
SRC = ROOT / "src" / "safetriage"

# Everything the act job imports from this project. test_act_side_modules_are_complete
# fails if act.py starts importing a module that is not listed here.
ACT_SIDE = ["act.py", "config.py", "github.py", "schema.py", "templates.py"]


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _triage() -> dict[str, Any]:
    return _load(WORKFLOWS / "triage.yml")


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *(ROOT / "examples").glob("install*.yml")])


def _walk(node: Any) -> list[Any]:
    """Every value in a parsed YAML document, at any depth."""
    found = [node]
    if isinstance(node, dict):
        for value in node.values():
            found.extend(_walk(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_walk(value))
    return found


# --- permissions -----------------------------------------------------------


def test_workflow_grants_nothing_by_default() -> None:
    assert _triage()["permissions"] == {}


def test_read_job_cannot_write() -> None:
    permissions = _triage()["jobs"]["read"]["permissions"]
    assert permissions == {"contents": "read", "issues": "read"}
    assert "write" not in permissions.values()


def test_act_job_can_write_issues_and_nothing_else() -> None:
    assert _triage()["jobs"]["act"]["permissions"] == {"contents": "read", "issues": "write"}


def test_there_are_exactly_two_jobs() -> None:
    assert set(_triage()["jobs"]) == {"read", "act"}


def test_act_runs_even_when_read_fails() -> None:
    act = _triage()["jobs"]["act"]
    assert act["needs"] == "read"
    assert "always()" in act["if"]


def test_both_jobs_have_a_timeout() -> None:
    for job in _triage()["jobs"].values():
        assert 1 <= job["timeout-minutes"] <= 10


# --- secrets ---------------------------------------------------------------


def test_act_job_gets_no_secret() -> None:
    text = yaml.safe_dump(_triage()["jobs"]["act"])
    assert "secrets." not in text
    assert "secrets[" not in text


def test_no_workflow_inherits_secrets() -> None:
    for path in _workflow_files():
        for value in _walk(_load(path)):
            assert value != "inherit", path.name


# --- issue text never enters an expression or a script ---------------------

_TEXT_IN_EXPRESSION = re.compile(
    r"github\.event\.issue\.(title|body)|github\.event\.issue\s*[}\]]|toJSON\(\s*github\.event"
    r"|github\.event\.comment|github\.event\.issue\.user",
    re.IGNORECASE,
)


def test_no_issue_text_in_any_workflow_expression() -> None:
    for path in _workflow_files():
        text = path.read_text(encoding="utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert not _TEXT_IN_EXPRESSION.search(code), path.name


def test_run_steps_contain_no_expressions() -> None:
    """Values reach scripts through `env:`. An expression in `run:` is pasted into the script."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job in _load(path)["jobs"].values():
            for step in job.get("steps", []):
                assert "${{" not in step.get("run", ""), (path.name, step.get("name"))


def test_act_job_only_receives_the_number_and_the_read_result() -> None:
    [step] = [s for s in _triage()["jobs"]["act"]["steps"] if "run" in s]
    assert step["env"] == {
        "PYTHONPATH": "${{ github.workspace }}/_safe-triage/src",
        "GITHUB_TOKEN": "${{ github.token }}",
        "ISSUE_NUMBER": "${{ github.event.issue.number }}",
        "READ_JOB_RESULT": "${{ needs.read.result }}",
        "READ_OUTPUT": "${{ needs.read.outputs.result }}",
    }


# --- supply chain and cache ------------------------------------------------

_PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def test_actions_are_pinned_to_a_full_commit() -> None:
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job in _load(path)["jobs"].values():
            for step in job.get("steps", []):
                if "uses" in step:
                    assert _PINNED.match(step["uses"]), (path.name, step["uses"])


def test_triage_checks_out_its_own_code_at_the_called_commit() -> None:
    for job in _triage()["jobs"].values():
        [checkout] = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
        assert checkout["with"]["repository"] == "${{ job.workflow_repository }}"
        assert checkout["with"]["ref"] == "${{ job.workflow_sha }}"
        assert checkout["with"]["persist-credentials"] is False


def test_triage_jobs_do_not_write_the_cache() -> None:
    text = (WORKFLOWS / "triage.yml").read_text(encoding="utf-8")
    assert "actions/cache" not in text
    assert _triage()["cache-mode"] == "none"
    for job in _triage()["jobs"].values():
        # A job-level value would override the workflow-level one.
        assert "cache-mode" not in job
        for step in job["steps"]:
            if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                # setup-uv saves a cache by default on hosted runners.
                assert step["with"]["enable-cache"] is False


# --- the act job's code does not read the issue text -----------------------


def _project_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("safetriage")
        ):
            found.add(node.module.removeprefix("safetriage").lstrip(".") + ".py")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("safetriage."):
                    found.add(alias.name.removeprefix("safetriage.") + ".py")
    return found


def test_act_side_modules_are_complete() -> None:
    seen = {"act.py"}
    queue = ["act.py"]
    while queue:
        for name in _project_imports(SRC / queue.pop()):
            if name not in seen:
                seen.add(name)
                queue.append(name)
    assert seen == set(ACT_SIDE)
    assert "read.py" not in seen


def _code_strings_and_names(path: Path) -> list[tuple[str, str]]:
    """(enclosing function, text) for each string literal, name and attribute, docstrings aside."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))

    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                found.append((function, node.value))
        elif isinstance(node, ast.Name):
            found.append((function, node.id))
        elif isinstance(node, ast.Attribute):
            found.append((function, node.attr))
        elif isinstance(node, ast.arg | ast.keyword) and node.arg:
            found.append((function, node.arg))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found


# The only places on the act side where a `body` field may be named: our own
# comment being posted, and the check for our own marker on existing comments.
_BODY_ALLOWED_IN = {"post_comment", "has_marker_comment"}
_WORD = re.compile(r"[A-Za-z_]+")


@pytest.mark.parametrize("module", ACT_SIDE)
def test_act_side_code_never_names_the_issue_text(module: str) -> None:
    for function, text in _code_strings_and_names(SRC / module):
        words = {word.lower() for word in _WORD.findall(text)}
        assert "github_event_path" not in words, (module, function)
        assert "title" not in words, (module, function)
        assert not words & {"bodytext", "bodyhtml"}, (module, function)
        if "body" in words:
            assert module == "github.py" and function in _BODY_ALLOWED_IN, (module, function)


def test_act_side_graphql_asks_only_for_number_and_label_names() -> None:
    tree = ast.parse((SRC / "github.py").read_text(encoding="utf-8"))
    queries = [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and "query(" in node.value.value
    ]
    assert len(queries) == 2
    allowed = {
        "query", "owner", "name", "number", "String", "Int", "repository", "issue",
        "labels", "first", "nodes",
    }  # fmt: skip
    for query in queries:
        assert set(_WORD.findall(query)) <= allowed


def test_act_side_rest_calls_never_fetch_an_issue_itself() -> None:
    """`GET /issues/{n}` returns the title and body. The act side only uses sub-resources."""
    text = (SRC / "github.py").read_text(encoding="utf-8")
    paths = re.findall(r'"(/(?:issues|labels|contents|repos|pulls)[^"]*)"', text)
    assert paths, "expected to find REST paths"
    for path in paths:
        assert not re.fullmatch(r"/issues/\{?\w+\}?", path), path
    assert sorted(set(paths)) == [
        "/contents/{quoted}",
        "/issues/{number}/comments",
        "/issues/{number}/comments?per_page=100&page={page}",
        "/issues/{number}/labels",
        "/labels/{urllib.parse.quote(name, safe='')}",
    ]
