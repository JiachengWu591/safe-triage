from __future__ import annotations

import json
from pathlib import Path

import pytest

from safetriage import read
from safetriage.schema import ReadResult, parse_result

TITLE = "TITLE-TEXT-THAT-MUST-NOT-LEAK"
BODY = "BODY-TEXT-THAT-MUST-NOT-LEAK $(touch /tmp/x) ${{ secrets.X }}"


def _env(tmp_path: Path, fixture: str | None = None) -> dict[str, str]:
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"issue": {"number": 12, "title": TITLE, "body": BODY}}), encoding="utf-8"
    )
    output = tmp_path / "output.txt"
    output.write_text("", encoding="utf-8")
    env = {"GITHUB_EVENT_PATH": str(event), "GITHUB_OUTPUT": str(output)}
    if fixture is not None:
        env["P0_FIXTURE"] = fixture
    return env


def _output(env: dict[str, str]) -> str:
    return Path(env["GITHUB_OUTPUT"]).read_text(encoding="utf-8")


def test_default_fixture_is_a_valid_result(tmp_path: Path) -> None:
    env = _env(tmp_path)
    assert read.main(env) == 0
    line = _output(env)
    assert line.startswith("result=") and line.endswith("\n") and line.count("\n") == 1
    assert parse_result(line.removeprefix("result=").strip()) == ReadResult(
        "triaged", ("bug",), (1,)
    )


def test_fail_fixture_fails_and_writes_nothing(tmp_path: Path) -> None:
    env = _env(tmp_path, "fail")
    assert read.main(env) == 1
    assert _output(env) == ""


def test_unknown_fixture_fails(tmp_path: Path) -> None:
    env = _env(tmp_path, "something-else")
    assert read.main(env) == 1
    assert _output(env) == ""


def test_missing_or_broken_event_fails(tmp_path: Path) -> None:
    assert read.main({}) == 1
    env = _env(tmp_path)
    Path(env["GITHUB_EVENT_PATH"]).write_text("{}", encoding="utf-8")
    assert read.main(env) == 1
    Path(env["GITHUB_EVENT_PATH"]).write_text('{"issue": {"number": "12"}}', encoding="utf-8")
    assert read.main(env) == 1


@pytest.mark.parametrize("fixture", [*read._FIXTURES, "fail", "unknown"])
def test_issue_text_never_reaches_the_log_or_the_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fixture: str
) -> None:
    env = _env(tmp_path, fixture)
    read.main(env)
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, _output(env)):
        assert "MUST-NOT-LEAK" not in text
