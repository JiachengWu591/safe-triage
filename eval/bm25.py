"""Keyword retrieval (BM25) that never looks past the issue being searched for.

Standard library only: if this method is chosen, the same code can run in the
read job without a new dependency.

Documents are added in ascending issue-number order. A query made from
position q sees only documents 0..q-1, and that also holds for the document
frequencies and the average length, not just for the results.
"""

from __future__ import annotations

import heapq
import math
import re
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9_]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
MAX_WORD = 40  # longer runs are hashes, tokens and base64


def tokenize(text: str) -> list[str]:
    """Lower-case words; runs of Chinese, Japanese or Korean become character pairs."""
    tokens: list[str] = []
    for match in _WORD.finditer(text.lower()):
        word = match.group()
        if word[0] <= "z":
            if 2 <= len(word) <= MAX_WORD:
                tokens.append(word)
        elif len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def issue_text(title: str, body: str, *, title_weight: int, body_chars: int) -> str:
    """The text to index or to search with. Template comments are not content."""
    body = _HTML_COMMENT.sub(" ", body)[:body_chars] if body_chars else ""
    return "\n".join([title] * title_weight + [body])


@dataclass
class BM25:
    k1: float = 1.2
    b: float = 0.75
    max_share: float = 0.1  # words in more than this share of the documents are skipped
    max_terms: int = 60  # the rarest words of a long query
    postings: dict[str, array[int]] = field(default_factory=dict)
    counts: dict[str, array[int]] = field(default_factory=dict)
    lengths: array[int] = field(default_factory=lambda: array("I"))
    total_before: array[int] = field(default_factory=lambda: array("Q", [0]))

    def add(self, tokens: Sequence[str]) -> None:
        position = len(self.lengths)
        for word, count in Counter(tokens).items():
            if word not in self.postings:
                self.postings[word] = array("I")
                self.counts[word] = array("H")
            self.postings[word].append(position)
            self.counts[word].append(min(count, 65535))
        self.lengths.append(len(tokens))
        self.total_before.append(self.total_before[-1] + len(tokens))

    @classmethod
    def build(cls, documents: Iterable[Sequence[str]], **options: float) -> BM25:
        index = cls(**options)  # type: ignore[arg-type]
        for tokens in documents:
            index.add(tokens)
        return index

    def search(
        self, tokens: Sequence[str], before: int | None = None, limit: int = 20
    ) -> list[tuple[int, float]]:
        """The best (position, score) pairs among the first `before` documents."""
        visible = len(self.lengths) if before is None else before
        if visible <= 0:
            return []
        average = max(1.0, self.total_before[visible] / visible)
        terms: list[tuple[float, str, int]] = []
        for word in set(tokens):
            postings = self.postings.get(word)
            if postings is None:
                continue
            seen = bisect_left(postings, visible)
            if seen == 0 or (seen > 50 and seen > self.max_share * visible):
                continue
            idf = math.log(1 + (visible - seen + 0.5) / (seen + 0.5))
            terms.append((idf, word, seen))
        terms.sort(key=lambda t: (-t[0], t[1]))

        k1, lengths = self.k1, self.lengths
        base, slope = k1 * (1 - self.b), k1 * self.b / average
        scores: dict[int, float] = {}
        for idf, word, seen in terms[: self.max_terms]:
            weight = idf * (k1 + 1)
            for position, count in zip(
                self.postings[word][:seen], self.counts[word][:seen], strict=True
            ):
                gain = weight * count / (count + base + slope * lengths[position])
                scores[position] = scores.get(position, 0.0) + gain
        # Ties go to the newer issue, so the order does not depend on the hash seed.
        return heapq.nlargest(limit, scores.items(), key=lambda item: (item[1], item[0]))

    def size_bytes(self) -> int:
        """Bytes of postings, counts and lengths as stored in the arrays."""
        arrays = [*self.postings.values(), *self.counts.values(), self.lengths]
        return sum(a.itemsize * len(a) for a in arrays)
