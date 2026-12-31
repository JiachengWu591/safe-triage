"""The statistics defined in eval/METRICS.md, section 2. Standard library only."""

from __future__ import annotations

import math
from collections.abc import Sequence

Z95 = 1.959964


def wilson(hits: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval, without continuity correction."""
    if total <= 0:
        return (0.0, 1.0)
    p = hits / total
    z2 = Z95 * Z95
    centre = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = Z95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / (1 + z2 / total)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(hits: int, total: int) -> str:
    """'12/50 = 24.0% [14.3, 37.4]'"""
    if total == 0:
        return "0/0"
    low, high = wilson(hits, total)
    return f"{hits}/{total} = {hits / total:.1%} [{low * 100:.1f}, {high * 100:.1f}]"


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    # In logarithms: comb(n, i) / 2**n overflows a float for the sizes used here.
    log_half_n = n * math.log(0.5)
    tail = 0.0
    for i in range(k + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_comb + log_half_n)
    return min(1.0, 2 * tail)


def discordant(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int]:
    """How many pairs only a got right, and how many only b."""
    if len(a) != len(b):
        raise ValueError("the two methods were not run on the same issues")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    return only_a, only_b


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


def percentile(values: Sequence[float], q: float) -> float:
    """The ceil(q * n)-th smallest value (nearest rank)."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]
