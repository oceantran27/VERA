"""Small exact statistics shared by the evaluation scripts: Holm adjustment and Fisher's exact test.

Wilcoxon tests are not here on purpose: `eval_compare.py` uses the scipy test, `blind_compare.py` a Monte Carlo sign test.
They answer the same question with different methods, so each keeps its own (see evidence.md before changing either).
"""
from __future__ import annotations

from math import comb


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[name] = running
    return adjusted


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p of the 2x2 table [[a, b], [c, d]]: the sum of the probabilities of the tables that are
    not more likely than the observed one. The tolerance is relative, so tiny tail probabilities are not inflated."""
    r1, c1, n = a + b, a + c, a + b + c + d

    def pmf(x: int) -> float:
        return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)

    p0 = pmf(a)
    return sum(pmf(x) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1) if pmf(x) <= p0 * (1 + 1e-9))
