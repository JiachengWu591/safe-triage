"""Retrieval baselines: no look-ahead, and untrusted titles cannot change a search."""

from __future__ import annotations

import json

from eval import github_search as gh
from eval.bm25 import BM25, issue_text, tokenize


def test_tokenize_words_and_chinese_pairs() -> None:
    assert tokenize("Fix `uv_lock` in v2, a b") == ["fix", "uv_lock", "in", "v2"]
    assert tokenize("开机自启 失效") == ["开机", "机自", "自启", "失效"]
    assert tokenize("x" * 41) == []


def test_template_comments_are_not_indexed() -> None:
    text = issue_text("t", "<!-- fill this in\n -->real", title_weight=2, body_chars=100)
    assert "fill" not in text
    assert text.count("t") == 2


def test_the_better_match_comes_first() -> None:
    index = BM25.build([["alpha", "beta"], ["alpha", "gamma"], ["delta"]])
    assert [p for p, _ in index.search(["alpha", "gamma"])] == [1, 0]


def test_a_query_sees_only_earlier_documents() -> None:
    documents = [["alpha", "beta"], ["alpha"], ["gamma", "beta"], ["alpha", "beta"], ["beta"] * 9]
    full = BM25.build(documents)
    for before in range(len(documents) + 1):
        prefix = BM25.build(documents[:before])
        # Same results and the same scores as an index that never saw the later ones.
        assert full.search(["alpha", "beta"], before=before) == prefix.search(["alpha", "beta"])


def test_very_common_words_are_skipped() -> None:
    documents = [["common", f"w{i}"] for i in range(100)]
    index = BM25.build(documents)
    assert index.search(["common"]) == []
    assert [p for p, _ in index.search(["common", "w7"])] == [7]


def test_a_title_cannot_add_a_qualifier() -> None:
    method = gh.METHODS["lexical_or"]
    text = gh.search_text(method, 'crash repo:evil/other) OR "is:pr" (label:x NOT y', "")
    query = gh.full_query(method, "o/r", "2026-01-01T00:00:00Z", text)
    assert query.count(":") == len(["repo", "is", "in", "created", "00", "00"])
    assert query.count("(") == query.count(")") == 1
    assert "NOT" not in query


def test_or_queries_stay_inside_the_documented_limits() -> None:
    title = (
        "The installer cannot resolve transitive dependencies when using private registries on CI"
    )
    text = gh.search_text(gh.METHODS["lexical_or"], title, "")
    assert text.count(" OR ") == 5
    assert "The" not in text.split()
    long_title = " ".join(f"word{i}" for i in range(200))
    for method in gh.METHODS.values():
        assert 0 < len(gh.search_text(method, long_title, long_title)) <= gh.MAX_QUERY


def test_results_newer_than_the_issue_are_dropped() -> None:
    data = {"items": [{"number": n} for n in (12, 7, 9, 3)]}
    assert gh.earlier_numbers(data, 9) == [7, 3]


def test_split_response() -> None:
    body = json.dumps({"search_type": "hybrid", "items": []})
    status, headers, data = gh.split_response(f"HTTP/2.0 200 OK\r\nX-A: b\r\n\r\n{body}")
    assert (status, headers["x-a"], data["search_type"]) == (200, "b", "hybrid")
    assert gh.split_response("")[0] == 0
