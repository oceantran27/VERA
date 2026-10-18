"""Hierarchy Resolution: real open gap vs. fake gap validation.

Rule-based concept subsumption validator: an open gap candidate at a given concept
is valid only if no more specific child concept in the graph already covers it.
"""

from __future__ import annotations

from typing import Hashable, TypeVar

from app.models import CanonicalConcept, SynthesisOutput

K = TypeVar("K", bound=Hashable)


def is_valid_open_gap(concept_id: str, concepts: list[CanonicalConcept]) -> bool:
    """False if some concept in `concepts` is a child (lists `concept_id` among its
    parent_concept_ids) of the given concept — a more specific concept already covers
    this gap.
    """

    return not any(concept_id in concept.parent_concept_ids for concept in concepts)


def entailment_verdict(a_implies_b: bool, b_implies_a: bool) -> tuple[str, str | None]:
    """Two-way entailment flags -> (label, parent).

    "A implies B" means every instance of A is an instance of B (A same as, or narrower
    than, B). Both -> SAME_CONCEPT; only A implies B -> PARENT_CHILD with parent "B";
    only B implies A -> PARENT_CHILD with parent "A"; neither -> NO_RELATION.
    """

    if a_implies_b and b_implies_a:
        return "SAME_CONCEPT", None
    if a_implies_b:
        return "PARENT_CHILD", "B"
    if b_implies_a:
        return "PARENT_CHILD", "A"
    return "NO_RELATION", None


def complete_link_clusters(keys: list[K], same_pairs: dict[frozenset, float]) -> list[list[K]]:
    """Complete-link clustering over judged-SAME pairs (P3_ConceptHierarchy).

    `same_pairs` maps frozenset({a, b}) -> score for every pair the judge called
    SAME_CONCEPT. Two clusters merge only if EVERY cross pair is in `same_pairs`
    (a pair never judged counts as "not the same"), so A~B and B~C without A~C never
    chain into one cluster. Pairs are tried in descending score order. Returns clusters
    in first-key order, members in input order.
    """

    cluster_of: dict[K, int] = {key: i for i, key in enumerate(keys)}
    members: dict[int, list[K]] = {i: [key] for i, key in enumerate(keys)}

    ordered = sorted(same_pairs.items(), key=lambda item: -item[1])
    for pair, _score in ordered:
        if len(pair) != 2:
            continue
        a, b = tuple(pair)
        ca, cb = cluster_of[a], cluster_of[b]
        if ca == cb:
            continue
        if all(frozenset((x, y)) in same_pairs for x in members[ca] for y in members[cb]):
            for key in members[cb]:
                cluster_of[key] = ca
            members[ca].extend(members.pop(cb))

    index = {key: i for i, key in enumerate(keys)}
    return [sorted(group, key=index.__getitem__) for group in sorted(members.values(), key=lambda g: min(index[k] for k in g))]


def agglomerative_clusters(
    keys: list[K], same_scores: dict[frozenset, float], threshold: float, linkage: str = "complete"
) -> list[list[K]]:
    """Agglomerative clustering over SAME scores (P3_ConceptHierarchy, SciCo-scored pairs).

    `same_scores` maps frozenset({a, b}) -> SAME score for the pairs judged SAME; any pair
    absent counts as 0. The two clusters with the highest linkage merge while that linkage is
    >= `threshold` (and > 0): `complete` = lowest cross-pair score (no chaining: A~B and B~C
    never merge A with C unless A~C), `average` = mean cross-pair score (the SciCo paper's
    choice). Ties break on the earliest keys, so the result is deterministic. Returns clusters
    in first-key order, members in input order.
    """

    if linkage not in ("complete", "average"):
        raise ValueError(f"linkage must be 'complete' or 'average', got {linkage!r}")

    index = {key: i for i, key in enumerate(keys)}
    cluster_of: dict[K, int] = dict(index)
    members: dict[int, list[K]] = {i: [key] for i, key in enumerate(keys)}
    pairs = [(tuple(pair), score) for pair, score in same_scores.items() if len(pair) == 2 and score > 0]

    def link(ca: int, cb: int) -> float:
        scores = [same_scores.get(frozenset((x, y)), 0.0) for x in members[ca] for y in members[cb]]
        return min(scores) if linkage == "complete" else sum(scores) / len(scores)

    while True:
        connected = {
            tuple(sorted((cluster_of[a], cluster_of[b]))) for (a, b), _ in pairs if cluster_of[a] != cluster_of[b]
        }
        best: tuple[float, int, int] | None = None
        for ca, cb in sorted(connected):
            value = link(ca, cb)
            if value >= threshold and value > 0 and (best is None or value > best[0]):
                best = (value, ca, cb)
        if best is None:
            break
        _, ca, cb = best
        for key in members[cb]:
            cluster_of[key] = ca
        members[ca].extend(members.pop(cb))

    return [sorted(group, key=index.__getitem__) for group in sorted(members.values(), key=lambda g: min(index[k] for k in g))]


def _find_cycle(adjacency: dict) -> list | None:
    """Return one directed cycle as a node list [n0, n1, ..., n0], or None."""

    color: dict = {}
    for start in list(adjacency):
        if color.get(start):
            continue
        stack = [(start, iter(adjacency.get(start, ())))]
        path = [start]
        color[start] = 1
        while stack:
            node, children = stack[-1]
            advanced = False
            for child in children:
                state = color.get(child, 0)
                if state == 1:
                    return path[path.index(child) :] + [child]
                if state == 0:
                    color[child] = 1
                    path.append(child)
                    stack.append((child, iter(adjacency.get(child, ()))))
                    advanced = True
                    break
            if not advanced:
                color[node] = 2
                path.pop()
                stack.pop()
    return None


def build_concept_dag(edges: list[tuple[K, K, float]]) -> tuple[dict[K, list[K]], list[str]]:
    """Turn (child, parent, score) edges into a DAG: child -> list of parents.

    Self loops and duplicate edges are dropped (duplicates keep the best score). While a
    directed cycle exists, its lowest-score edge is removed and a warning is recorded
    (flag-and-fix, never a crash). Parents are returned best-score first.
    """

    best: dict[tuple[K, K], float] = {}
    for child, parent, score in edges:
        if child == parent:
            continue
        key = (child, parent)
        best[key] = max(score, best.get(key, float("-inf")))

    warnings: list[str] = []
    while True:
        adjacency: dict = {}
        for (child, parent) in best:
            adjacency.setdefault(parent, []).append(child)  # walk parent -> child
        cycle = _find_cycle(adjacency)
        if cycle is None:
            break
        cycle_edges = [(cycle[i + 1], cycle[i]) for i in range(len(cycle) - 1)]  # (child, parent)
        weakest = min(cycle_edges, key=lambda e: best[e])
        warnings.append(
            f"Removed weakest hierarchy edge {weakest[0]!r} -> parent {weakest[1]!r} "
            f"(score {best[weakest]:.3f}) to break a cycle of length {len(cycle) - 1}."
        )
        del best[weakest]

    parents_by_child: dict = {}
    for (child, parent), score in sorted(best.items(), key=lambda item: -item[1]):
        parents_by_child.setdefault(child, []).append(parent)
    return parents_by_child, warnings


def filter_valid_open_gaps(
    synthesis: SynthesisOutput, concepts: list[CanonicalConcept]
) -> tuple[SynthesisOutput, list[str]]:
    """Drop open_gap candidates whose concept_id is covered by a more specific child
    concept. Gaps with no concept_id (couldn't be matched to a resolved concept) pass
    through unchanged — there's no structural signal to reject them on.
    """

    kept = []
    removed_gap_texts: list[str] = []
    for gap in synthesis.open_gaps:
        if gap.concept_id is not None and not is_valid_open_gap(gap.concept_id, concepts):
            removed_gap_texts.append(gap.text)
            continue
        kept.append(gap)

    if not removed_gap_texts:
        return synthesis, []

    filtered = synthesis.model_copy(update={"open_gaps": kept})
    return filtered, removed_gap_texts
