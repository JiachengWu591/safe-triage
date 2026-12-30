"""The read job. In P0 it calls no model: it hands over a hard-coded result.

P0 only proves the plumbing: two jobs, their permissions, the hand-over and
the failure paths. Which canned result is handed over is chosen by the
`P0_FIXTURE` variable, which the calling workflow sets. The model, retrieval
and abuse limits arrive in P3 and replace the fixtures.

Nothing read from the issue is ever printed. The log of a public repository
is public.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from safetriage.schema import ReadResult, dump_result

# Canned outputs for P0. The values that are not valid results exist to
# exercise the act job's refusals in a real run.
_FIXTURES: dict[str, str] = {
    "ok": dump_result(ReadResult("triaged", ("bug",), (1,))),
    "labels_only": dump_result(ReadResult("triaged", ("bug",), ())),
    "needs_person": dump_result(ReadResult("needs_person", (), ())),
    "label_not_in_list": dump_result(ReadResult("triaged", ("wontfix",), ())),
    "label_not_in_repository": dump_result(ReadResult("triaged", ("no-such-label",), ())),
    "duplicate_not_older": dump_result(ReadResult("triaged", (), (999999,))),
    "extra_field": '{"schema":1,"outcome":"triaged","labels":["bug"],"duplicates":[],"note":"x"}',
    "not_json": "this is not json",
}
_FAIL = "fail"


def _load_issue(event_path: str) -> tuple[int, str, str]:
    """Read the number, title and body from the event file.

    The text is never interpolated into a command or a workflow expression;
    this file is the only way it enters the job.
    """
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    issue = event["issue"]
    number = issue["number"]
    if type(number) is not int:
        raise ValueError("bad issue number")
    return number, str(issue.get("title") or ""), str(issue.get("body") or "")


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    fixture = env.get("P0_FIXTURE") or "ok"

    try:
        number, _title, _body = _load_issue(env["GITHUB_EVENT_PATH"])
    except (KeyError, OSError, ValueError, TypeError):
        print("safe-triage read: cannot read the issue from the event file", flush=True)
        return 1

    if fixture == _FAIL:
        print(f"safe-triage read: issue {number}: failing on purpose (P0 fixture)", flush=True)
        return 1
    if fixture not in _FIXTURES:
        print(f"safe-triage read: issue {number}: unknown P0 fixture", flush=True)
        return 1

    with Path(env["GITHUB_OUTPUT"]).open("a", encoding="utf-8", newline="\n") as output:
        output.write(f"result={_FIXTURES[fixture]}\n")
    print(f"safe-triage read: issue {number}: handed over P0 fixture", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
