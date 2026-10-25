"""Hierarchy Resolution: real open gap vs. fake gap validation.

Rule-based concept subsumption validator: an open gap candidate at a given concept
is valid only if no more specific child concept in the graph already covers it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Hashable, TypeVar

from app.models import CanonicalConcept, Claim, SynthesisOutput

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


@dataclass(frozen=True)
class CoverageGap:
    """An empty Method x Task cell (P7_CoverageGrid) with the context needed to phrase it."""

    method_concept_id: str
    task_concept_id: str
    method_name: str
    task_name: str
    other_tasks: tuple[str, ...]  # tasks the method is used for, most supported first
    other_methods: tuple[str, ...]  # methods used for the task, most supported first
    support: int  # min(papers using the method, papers on the task)

    def template_text(self) -> str:
        return (
            f"In the surveyed set, no paper applies {self.method_name} to {self.task_name}, although "
            f"{self.method_name} is used for other tasks and {self.task_name} is addressed with other methods."
        )


def _concept_type_and_name(concept: CanonicalConcept) -> tuple[str, str]:
    types = Counter(mention.entity_type for mention in concept.member_mentions)
    entity_type = types.most_common(1)[0][0] if types else ""
    texts = Counter(mention.text for mention in concept.member_mentions)
    name = min(texts, key=lambda text: (-texts[text], len(text), text)) if texts else concept.definition
    return entity_type, name


def build_coverage_gaps(
    claims: list[Claim], concepts: list[CanonicalConcept], max_gaps: int
) -> list[CoverageGap]:
    """Method x Task grid over the surveyed set; returns the best-supported grounded gaps.

    A paper fills cell (m, t) when it has a mention of m (or of any descendant concept of m in the
    P3 tree) and a mention of t (or of a descendant) in its abstract. A gap is an empty cell whose
    row and column each have another filled cell, unless an ancestor of m (or of t) already fills the
    cell. Gaps are ranked by min(papers of m, papers of t), ties by name, and cut at `max_gaps`.
    """

    if max_gaps <= 0:
        return []
    info = {concept.concept_id: _concept_type_and_name(concept) for concept in concepts}
    children: dict[str, list[str]] = {}
    for concept in concepts:
        for parent_id in concept.parent_concept_ids:
            children.setdefault(parent_id, []).append(concept.concept_id)

    direct: dict[str, set[str]] = {}
    for claim in claims:
        for mention in claim.entities:
            if mention.concept_id is not None:
                direct.setdefault(mention.concept_id, set()).add(claim.paper_id)

    def descendants(concept_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(children.get(concept_id, []))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(children.get(current, []))
        return seen

    papers_of: dict[str, set[str]] = {}
    for concept_id in info:
        papers = set(direct.get(concept_id, set()))
        for descendant in descendants(concept_id):
            papers |= direct.get(descendant, set())
        papers_of[concept_id] = papers

    parents_of = {concept.concept_id: concept.parent_concept_ids for concept in concepts}

    def ancestors(concept_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(parents_of.get(concept_id, []))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(parents_of.get(current, []))
        return seen

    methods = sorted(cid for cid, (kind, _) in info.items() if kind == "Method" and papers_of[cid])
    tasks = sorted(cid for cid, (kind, _) in info.items() if kind == "Task" and papers_of[cid])

    def filled(method_id: str, task_id: str) -> bool:
        return bool(papers_of[method_id] & papers_of[task_id])

    def by_support(concept_ids: list[str]) -> tuple[str, ...]:
        ordered = sorted(concept_ids, key=lambda cid: (-len(papers_of[cid]), info[cid][1]))
        return tuple(info[cid][1] for cid in ordered)

    gaps: list[CoverageGap] = []
    for method_id in methods:
        row = [task_id for task_id in tasks if filled(method_id, task_id)]
        if not row:
            continue
        for task_id in tasks:
            if filled(method_id, task_id):
                continue
            column = [other for other in methods if filled(other, task_id)]
            if not column:
                continue
            if any(filled(anc, task_id) for anc in ancestors(method_id) if anc in papers_of and info[anc][0] == "Method"):
                continue
            if any(filled(method_id, anc) for anc in ancestors(task_id) if anc in papers_of and info[anc][0] == "Task"):
                continue
            gaps.append(
                CoverageGap(
                    method_concept_id=method_id,
                    task_concept_id=task_id,
                    method_name=info[method_id][1],
                    task_name=info[task_id][1],
                    other_tasks=by_support(row)[:3],
                    other_methods=by_support(column)[:3],
                    support=min(len(papers_of[method_id]), len(papers_of[task_id])),
                )
            )
    gaps.sort(key=lambda gap: (-gap.support, gap.method_name, gap.task_name))
    return gaps[:max_gaps]
