"""The cleaning rules behind the frozen sets, on made-up issues. No network."""

from __future__ import annotations

import datetime as dt
from typing import Any

from eval import build_set as bs

REPO = "octo/demo"
T0 = "2026-01-01T00:00:00Z"


def at(seconds: int) -> str:
    moment = bs.parse_time(T0) + dt.timedelta(seconds=seconds)
    return moment.isoformat().replace("+00:00", "Z")


def user(login: str) -> dict[str, str]:
    return {"__typename": "User", "login": login}


def bot(login: str) -> dict[str, str]:
    return {"__typename": "Bot", "login": login}


def issue(number: int = 50, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "number": number,
        "title": "t",
        "body": "b",
        "createdAt": T0,
        "state": "OPEN",
        "stateReason": None,
        "author": user("reporter"),
        "labels": {"nodes": []},
        "duplicateOf": None,
    }
    base.update(extra)
    return base


def labeled(name: str, seconds: int, actor: dict[str, str] | None) -> dict[str, Any]:
    return {
        "__typename": "LabeledEvent",
        "createdAt": at(seconds),
        "label": {"name": name},
        "actor": actor,
    }


def closed(seconds: int, actor: dict[str, str] | None, reason: str = "DUPLICATE") -> dict[str, Any]:
    return {
        "__typename": "ClosedEvent",
        "createdAt": at(seconds),
        "stateReason": reason,
        "actor": actor,
    }


def comment(seconds: int, author: dict[str, str] | None, body: str) -> dict[str, Any]:
    return {"createdAt": at(seconds), "author": author, "body": body}


def duplicate_issue(number: int = 50, target: int | None = 7, repo: str = REPO) -> dict[str, Any]:
    of = None
    if target is not None:
        of = {"number": target, "repository": {"nameWithOwner": repo}}
    return issue(number, state="CLOSED", stateReason="DUPLICATE", duplicateOf=of)


# --------------------------------------------------------------------------- actors


def test_actor_kinds() -> None:
    assert bs.actor_kind(bot("github-actions")) == "bot"
    assert bs.actor_kind(user("fluttergithubbot")) == "bot"
    assert bs.actor_kind(user("some-helper-bot")) == "bot"
    assert bs.actor_kind(user("maintainer")) == "human"
    assert bs.actor_kind(user("DungeonRobot")) == "human"  # a person whose name ends in "bot"
    assert bs.actor_kind(None) == "unknown"


# --------------------------------------------------------------------------- text


def test_duplicate_lines_are_removed() -> None:
    body = "It crashes.\nDuplicate of #12\n\nSteps: run it."
    text, lines, later = bs.strip_later_additions(body, 50, REPO)
    assert "Duplicate" not in text
    assert "It crashes." in text and "Steps: run it." in text
    assert (lines, later) == (1, 0)


def test_duplicate_line_variants() -> None:
    for line in (
        "duplicate of #12",
        "> Duplicate of https://github.com/octo/demo/issues/12",
        "Closing as duplicate of #12.",
        "dupe of #12",
        "**Duplicate of #12**",
        "重复 #12",
    ):
        _, lines, _ = bs.strip_later_additions(f"first\n{line}\nlast", 50, REPO)
        assert lines == 1, line


def test_a_sentence_that_mentions_a_duplicate_is_kept() -> None:
    body = "This might be a duplicate of #12 but the stack trace differs."
    text, lines, later = bs.strip_later_additions(body, 50, REPO)
    assert text == body
    assert (lines, later) == (0, 0)


def test_references_to_later_numbers_are_removed() -> None:
    url = "https://github.com/octo/demo/issues/90#issuecomment-1"
    body = f"See #12 and #77, also {url} and other/repo#99."
    text, lines, later = bs.strip_later_additions(body, 50, REPO)
    assert "#12" in text
    assert "#77" not in text
    assert "issues/90" not in text
    assert "other/repo#99" in text
    assert (lines, later) == (0, 2)


def test_mentioned_numbers_only_counts_this_repository() -> None:
    text = "- #5\n- octo/demo#6\n- https://github.com/octo/demo/pull/8\n- elsewhere/x#9"
    assert bs.mentioned_numbers(text, REPO) == {5, 6, 8}


def test_original_title_comes_from_the_first_rename() -> None:
    events = [
        {
            "__typename": "RenamedTitleEvent",
            "createdAt": at(900),
            "previousTitle": "b",
            "currentTitle": "c",
        },
        {
            "__typename": "RenamedTitleEvent",
            "createdAt": at(300),
            "previousTitle": "a",
            "currentTitle": "b",
        },
    ]
    assert bs.original_title("c", events) == ("a", True)
    assert bs.original_title("c", []) == ("c", False)


def test_first_revision_needs_the_creation_edit() -> None:
    item = issue(includesCreatedEdit=True)
    edits = {
        "userContentEdits": {"nodes": [{"editedAt": T0, "createdAt": at(40), "diff": "first"}]}
    }
    details: dict[str, dict[int, Any]] = {"timeline": {}, "comments": {}, "edits": {50: edits}}
    assert bs.first_revision(item, details) == "first"
    late = {"userContentEdits": {"nodes": [{"editedAt": at(40), "createdAt": at(40), "diff": "x"}]}}
    details["edits"][50] = late
    assert bs.first_revision(item, details) is None
    assert bs.first_revision(issue(includesCreatedEdit=False), details) is None


def test_chinese_titles() -> None:
    assert bs.is_chinese_title("更新后无法启动")
    assert not bs.is_chinese_title("Crash on start")
    assert not bs.is_chinese_title("起動できません")


# --------------------------------------------------------------------------- labels


def test_only_labels_a_person_added_after_creation_count() -> None:
    item = issue(labels={"nodes": [{"name": n} for n in ("bug", "area:ui", "triage", "windows")]})
    events = [
        labeled("bug", 1, user("reporter")),  # came with the template
        labeled("triage", 300, bot("helper")),  # a bot
        labeled("area:ui", 3600, user("maintainer")),
        labeled("windows", 7200, None),  # deleted account
        labeled("question", 7300, user("maintainer")),  # added, later taken off again
    ]
    view = bs.label_view(item, events)
    assert view.gold == ["area:ui"]
    assert view.at_creation == ["bug"]
    assert view.human_then_removed == ["question"]
    assert (view.bot_events, view.unknown_events) == (1, 1)


def test_a_label_present_at_creation_is_never_gold() -> None:
    item = issue(labels={"nodes": [{"name": "bug"}]})
    events = [labeled("bug", 2, user("reporter")), labeled("bug", 5000, user("maintainer"))]
    assert bs.label_view(item, events).gold == []


def test_sixty_seconds_is_still_creation() -> None:
    item = issue(labels={"nodes": [{"name": "a"}, {"name": "b"}]})
    events = [labeled("a", 60, user("reporter")), labeled("b", 61, user("reporter"))]
    view = bs.label_view(item, events)
    assert view.at_creation == ["a"]
    assert view.gold == ["b"]
    assert view.human_events_within_window == 1


# --------------------------------------------------------------------------- duplicates


def test_a_person_closing_as_duplicate() -> None:
    view = bs.duplicate_view(duplicate_issue(), [closed(500, user("maintainer"))], [], REPO)
    assert view.closed_as_duplicate and view.target == 7
    assert view.judge == "human" and not view.closed_by_author


def test_the_author_closing_their_own_issue() -> None:
    view = bs.duplicate_view(duplicate_issue(), [closed(500, user("reporter"))], [], REPO)
    assert view.judge == "human" and view.closed_by_author


def test_a_bot_closing_without_a_person() -> None:
    comments = [comment(400, bot("sweeper"), "Duplicate of #7")]
    view = bs.duplicate_view(duplicate_issue(), [closed(500, bot("sweeper"))], comments, REPO)
    assert view.judge == "bot"
    assert bs.classify(view, 50, [7, 50]) == ("duplicate_machine", [])


def test_a_bot_carrying_out_a_persons_command() -> None:
    comments = [comment(400, user("maintainer"), "/duplicate of #7")]
    view = bs.duplicate_view(duplicate_issue(), [closed(500, bot("sweeper"))], comments, REPO)
    assert view.judge == "human_via_bot"


def test_a_robot_comment_under_a_persons_account() -> None:
    comments = [comment(499, user("maintainer"), "\U0001f916 Thanks, this matches #7.")]
    view = bs.duplicate_view(duplicate_issue(), [closed(500, user("maintainer"))], comments, REPO)
    assert view.judge == "robot_comment"
    assert bs.classify(view, 50, [7, 50])[0] == "duplicate_machine"


def test_bot_hints_before_the_close_are_recorded() -> None:
    comments = [
        comment(30, bot("suggester"), "Possibly the same: #7, #9"),
        comment(900, bot("suggester"), "Later note about #11"),
    ]
    view = bs.duplicate_view(duplicate_issue(), [closed(500, user("maintainer"))], comments, REPO)
    assert view.judge == "human"
    assert view.bot_mentions == {7, 9}


def test_targets_in_other_repositories_and_missing_targets() -> None:
    other = bs.duplicate_view(
        duplicate_issue(repo="else/where"), [closed(500, user("maintainer"))], [], REPO
    )
    assert bs.classify(other, 50, None) == ("duplicate_other_repo", [])
    missing = bs.duplicate_view(
        duplicate_issue(target=None), [closed(500, user("maintainer"))], [], REPO
    )
    assert bs.classify(missing, 50, None) == ("duplicate_no_target", [])


def test_a_duplicate_label_without_the_close_reason_is_set_aside() -> None:
    item = issue(
        state="CLOSED", stateReason="NOT_PLANNED", labels={"nodes": [{"name": "duplicate"}]}
    )
    events = [
        labeled("duplicate", 900, user("maintainer")),
        closed(901, user("maintainer"), "NOT_PLANNED"),
    ]
    view = bs.duplicate_view(item, events, [], REPO)
    assert view.other_signal
    assert bs.classify(view, 50, None) == ("duplicate_other_signal", [])


def test_a_mark_on_the_canonical_issue_says_nothing_about_it() -> None:
    def mark(canonical: int) -> dict[str, Any]:
        return {
            "__typename": "MarkedAsDuplicateEvent",
            "createdAt": at(900),
            "actor": user("maintainer"),
            "canonical": {"__typename": "Issue", "number": canonical},
        }

    assert not bs.marks_this_issue(mark(50), 50)
    assert bs.marks_this_issue(mark(7), 50)
    kept = bs.duplicate_view(issue(50), [mark(50)], [], REPO)
    assert not kept.other_signal
    assert bs.duplicate_view(issue(50), [mark(7)], [], REPO).other_signal


def test_clusters_join_everything_that_is_linked() -> None:
    clusters = bs.build_clusters({20: 10, 30: 10, 40: 30, 70: 60})
    assert clusters[40] == [10, 20, 30, 40]
    assert clusters[10] is clusters[20]
    assert clusters[60] == [60, 70]
    assert 99 not in clusters


def test_any_earlier_member_of_the_cluster_is_an_answer() -> None:
    clusters = bs.build_clusters({20: 10, 30: 10, 40: 30})
    view = bs.duplicate_view(duplicate_issue(40, 30), [closed(500, user("maintainer"))], [], REPO)
    assert bs.classify(view, 40, clusters[40]) == ("duplicate", [10, 20, 30])


def test_a_duplicate_whose_cluster_has_nothing_earlier_is_listed_apart() -> None:
    clusters = bs.build_clusters({50: 80})
    view = bs.duplicate_view(duplicate_issue(50, 80), [closed(500, user("maintainer"))], [], REPO)
    assert bs.classify(view, 50, clusters[50]) == ("duplicate_no_earlier", [])


def test_the_later_issue_that_others_were_closed_into() -> None:
    clusters = bs.build_clusters({50: 80})
    view = bs.duplicate_view(issue(80), [], [], REPO)
    assert bs.classify(view, 80, clusters[80]) == ("canonical_with_earlier", [50])
    assert bs.classify(view, 81, None) == ("not_duplicate", [])


# --------------------------------------------------------------------------- order


def test_rank_is_fixed_and_differs_between_repositories() -> None:
    assert bs.rank_key("octo/demo", 1) == bs.rank_key("Octo/Demo", 1)
    assert bs.rank_key("octo/demo", 1) != bs.rank_key("octo/demo", 2)
    assert bs.rank_key("octo/demo", 1) != bs.rank_key("octo/other", 1)
    assert bs.rank_key("octo/demo", 1).startswith("2a99fcf692f2db5c")
