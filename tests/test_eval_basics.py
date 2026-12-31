"""The statistics, the test-split lock and the label lists of eval/METRICS.md."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from eval import dataset, stats


def test_wilson_matches_published_values() -> None:
    low, high = stats.wilson(81, 263)  # Newcombe 1998, table I, method 3
    assert (round(low, 4), round(high, 4)) == (0.2553, 0.3662)
    low, high = stats.wilson(0, 20)
    assert low == 0.0
    assert round(high, 4) == 0.1611


def test_mcnemar_exact_small_cases() -> None:
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert stats.mcnemar_exact(5, 5) == 1.0
    assert stats.mcnemar_exact(2, 8) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert 0.0 <= stats.mcnemar_exact(700, 1300) < 1e-30


def test_holm_is_monotone_and_keeps_the_order_given() -> None:
    assert stats.holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert stats.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(1, 21)]
    assert stats.percentile(values, 0.95) == 19.0
    assert stats.percentile(values, 0.5) == 10.0
    assert stats.percentile([7.0], 0.95) == 7.0


def test_discordant_needs_paired_input() -> None:
    assert stats.discordant([True, True, False], [True, False, True]) == (1, 1)
    with pytest.raises(ValueError):
        stats.discordant([True], [True, False])


def test_the_test_split_is_locked() -> None:
    with pytest.raises(dataset.TestSplitLocked):
        dataset.load_rows("astral-sh/uv", "test")


def test_dev_rows_come_in_rank_order_and_hold_no_test_row() -> None:
    rows = dataset.load_rows("astral-sh/uv")
    assert len(rows) == 4406
    assert {r.split for r in rows} == {"dev"}
    assert [r.rank for r in rows] == list(range(1, len(rows) + 1))


def test_the_test_only_repository_is_not_a_dev_repository() -> None:
    assert "1Panel-dev/1Panel" not in dataset.DEV_REPOS
    assert dataset.load_rows("1Panel-dev/1Panel") == []


@pytest.mark.parametrize("repo", dataset.DEV_REPOS)
def test_label_lists_follow_the_counting_rule(repo: str) -> None:
    data = json.loads(dataset.LABELS_FILE.read_text(encoding="utf-8"))
    names = dataset.load_allowlist(repo)
    counts = Counter(name for row in dataset.load_rows(repo) for name in row.labels)
    assert len(names) == len(set(names)) <= data["max_labels"]
    assert all(counts[name] >= data["min_dev_count"] for name in names)
    # Listed from the most to the least frequent, so the first one is the baseline's guess.
    assert [counts[name] for name in names] == sorted((counts[n] for n in names), reverse=True)


def test_no_label_list_leaks_the_duplicate_verdict() -> None:
    data = json.loads(dataset.LABELS_FILE.read_text(encoding="utf-8"))
    assert not [n for names in data["repos"].values() for n in names if "dup" in n.lower()]
