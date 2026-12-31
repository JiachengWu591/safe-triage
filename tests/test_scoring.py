"""The scoring rules of eval/METRICS.md, on made-up issues."""

from __future__ import annotations

from eval.dataset import Row
from eval.fusion import fuse
from eval.label_baseline import answer, guess
from eval.score_retrieval import hit
from eval.score_threshold import loosest_line, pointed, precision_counts


def row(number: int, kind: str, answers: tuple[int, ...] = ()) -> Row:
    return Row("o/r", number, "dev", number, kind, frozenset(answers))


def test_any_earlier_member_of_the_cluster_counts_but_only_in_the_first_five() -> None:
    issue = row(9, "duplicate", (3, 5))
    assert hit(issue, [8, 7, 6, 4, 5])
    assert not hit(issue, [8, 7, 6, 4, 2, 5])


def test_only_candidates_over_the_line_are_pointed_at_and_at_most_three() -> None:
    found = [(4, 9.0), (3, 8.0), (2, 7.0), (1, 6.5)]
    assert pointed(found, 7.5) == [4, 3]
    assert pointed(found, 0.0) == [4, 3, 2]


def test_the_line_keeps_false_alarms_within_two_percent() -> None:
    sample = [row(n, "not_duplicate") for n in range(1, 101)]
    scored = {("o/r", n): [(0, float(n))] for n in range(1, 101)}
    line = loosest_line(sample, scored)
    assert sum(bool(pointed(scored["o/r", n], line)) for n in range(1, 101)) == 2


def test_the_line_stays_within_the_limit_when_scores_tie() -> None:
    sample = [row(n, "not_duplicate") for n in range(1, 101)]
    scored = {("o/r", n): [(0, 1.0 if n <= 5 else 0.0)] for n in range(1, 101)}
    line = loosest_line(sample, scored)
    assert sum(bool(pointed(scored["o/r", n], line)) for n in range(1, 101)) == 0


def test_precision_counts_each_kind_as_written() -> None:
    sample = [
        row(10, "duplicate", (1,)),  # right
        row(11, "duplicate", (2,)),  # pointed at the wrong one: wrong
        row(12, "not_duplicate"),  # wrong
        row(13, "canonical_with_earlier", (1,)),  # named its earlier report: left out
        row(14, "canonical_with_earlier", (2,)),  # named something else: wrong
        row(15, "duplicate_no_target"),  # no usable answer: left out
        row(16, "duplicate", (1,)),  # nothing pointed at: not part of precision
    ]
    scored = {("o/r", n): [(1, 1.0)] for n in range(10, 16)} | {("o/r", 16): [(1, 0.1)]}
    assert precision_counts(sample, scored, 0.5) == (1, 4)


def test_the_baseline_skips_labels_already_on_the_issue() -> None:
    issue = Row("o/r", 1, "dev", 1, "not_duplicate", labels=("P1", "ui"), at_creation=("bug",))
    assert answer(issue, ["bug", "ui"]) == {"ui"}
    assert guess(issue, ["bug", "ui"]) == "ui"
    assert guess(issue, ["bug"]) is None


def test_fusion_prefers_what_both_methods_found() -> None:
    assert fuse([[1, 2, 3], [4, 2, 5]])[0] == 2
    assert fuse([[7, 8]]) == [7, 8]
    # Equal scores: the newer issue first, so the order never depends on the input order.
    assert fuse([[1], [2]]) == fuse([[2], [1]]) == [2, 1]
