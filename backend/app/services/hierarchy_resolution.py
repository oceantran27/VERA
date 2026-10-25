"""Hierarchy Resolution: real open gap vs. fake gap validation.

Rule-based concept subsumption validator: an open gap candidate at a given concept
is valid only if no more specific child concept in the graph already covers it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from app.models import CanonicalConcept, Claim, SentenceUnit, SynthesisOutput


def is_valid_open_gap(concept_id: str, concepts: list[CanonicalConcept]) -> bool:
    """False if some concept in `concepts` is a child (lists `concept_id` among its
    parent_concept_ids) of the given concept — a more specific concept already covers
    this gap.
    """

    return not any(concept_id in concept.parent_concept_ids for concept in concepts)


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


@dataclass(frozen=True)
class GridStats:
    """What the Method x Task grid looked like, so zero gaps is explainable."""

    methods: int  # Method concepts with at least one paper
    tasks: int  # Task concepts with at least one paper
    filled_cells: int
    empty_cells: int
    dropped_no_neighbor: int  # empty cells whose row or column has no other filled cell
    dropped_by_ancestor: int  # empty cells already filled through an ancestor concept
    gaps_found: int  # grounded gaps before the `max_gaps` cut

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PaperRelation:
    """Deterministic paper-to-paper relation read off the Method x Task grid (design §5.1.5)."""

    paper_a: str
    paper_b: str
    kind: str  # "alternative" (same task, different method) or "same_method" (same method, different task)
    concept_name: str  # the shared task for "alternative", the shared method for "same_method"


def paper_relations(
    claims: Sequence[Claim | SentenceUnit], concepts: list[CanonicalConcept]
) -> list[PaperRelation]:
    """Pairs of papers sharing a Task concept but no Method concept ("alternative"), or a Method concept but
    no Task concept ("same_method"). Matching uses each paper's own concepts, without the roll-up to
    ancestors, so a relation is only claimed where both abstracts mention the same concept."""

    info = {concept.concept_id: _concept_type_and_name(concept) for concept in concepts}
    by_paper: dict[str, dict[str, set[str]]] = {}
    for item in claims:
        for mention in item.entities if isinstance(item, Claim) else item.mentions:
            kind = info.get(mention.concept_id or "", ("", ""))[0]
            if kind in ("Method", "Task"):
                by_paper.setdefault(item.paper_id, {"Method": set(), "Task": set()})[kind].add(mention.concept_id)

    def label(concept_ids: set[str]) -> str:
        return min((info[cid][1] for cid in concept_ids), key=lambda name: (len(name), name))

    relations: list[PaperRelation] = []
    paper_ids = sorted(by_paper)
    for index, paper_a in enumerate(paper_ids):
        for paper_b in paper_ids[index + 1 :]:
            a, b = by_paper[paper_a], by_paper[paper_b]
            shared_tasks = a["Task"] & b["Task"]
            shared_methods = a["Method"] & b["Method"]
            if shared_tasks and not shared_methods and a["Method"] and b["Method"]:
                relations.append(PaperRelation(paper_a, paper_b, "alternative", label(shared_tasks)))
            elif shared_methods and not shared_tasks and a["Task"] and b["Task"]:
                relations.append(PaperRelation(paper_a, paper_b, "same_method", label(shared_methods)))
    return relations


def build_coverage_gaps(
    claims: Sequence[Claim | SentenceUnit], concepts: list[CanonicalConcept], max_gaps: int
) -> list[CoverageGap]:
    return build_coverage_grid(claims, concepts, max_gaps)[0]


def build_coverage_grid(
    claims: Sequence[Claim | SentenceUnit], concepts: list[CanonicalConcept], max_gaps: int
) -> tuple[list[CoverageGap], GridStats]:
    """Method x Task grid over the surveyed set; returns the best-supported grounded gaps and grid stats.

    `claims` are `Claim`s (SciCo path) or `SentenceUnit`s (LLM concept graph); either way each carries a
    `paper_id` and mentions with `concept_id` set.

    A paper fills cell (m, t) when it has a mention of m (or of any descendant concept of m in the
    P3 tree) and a mention of t (or of a descendant) in its abstract. A gap is an empty cell whose
    row and column each have another filled cell, unless an ancestor of m (or of t) already fills the
    cell. Gaps are ranked by min(papers of m, papers of t), ties by name, and cut at `max_gaps`.
    """

    if max_gaps <= 0:
        return [], GridStats(0, 0, 0, 0, 0, 0, 0)
    info = {concept.concept_id: _concept_type_and_name(concept) for concept in concepts}
    children: dict[str, list[str]] = {}
    for concept in concepts:
        for parent_id in concept.parent_concept_ids:
            children.setdefault(parent_id, []).append(concept.concept_id)

    direct: dict[str, set[str]] = {}
    for item in claims:
        # A Claim keeps its mentions in `entities`, a SentenceUnit (P3 LLM path) in `mentions`.
        for mention in item.entities if isinstance(item, Claim) else item.mentions:
            if mention.concept_id is not None:
                direct.setdefault(mention.concept_id, set()).add(item.paper_id)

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
    filled_cells = empty_cells = dropped_no_neighbor = dropped_by_ancestor = 0
    for method_id in methods:
        row = [task_id for task_id in tasks if filled(method_id, task_id)]
        filled_cells += len(row)
        empty_cells += len(tasks) - len(row)
        if not row:
            dropped_no_neighbor += len(tasks)
            continue
        for task_id in tasks:
            if filled(method_id, task_id):
                continue
            column = [other for other in methods if filled(other, task_id)]
            if not column:
                dropped_no_neighbor += 1
                continue
            if any(filled(anc, task_id) for anc in ancestors(method_id) if anc in papers_of and info[anc][0] == "Method"):
                dropped_by_ancestor += 1
                continue
            if any(filled(method_id, anc) for anc in ancestors(task_id) if anc in papers_of and info[anc][0] == "Task"):
                dropped_by_ancestor += 1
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
    stats = GridStats(
        methods=len(methods),
        tasks=len(tasks),
        filled_cells=filled_cells,
        empty_cells=empty_cells,
        dropped_no_neighbor=dropped_no_neighbor,
        dropped_by_ancestor=dropped_by_ancestor,
        gaps_found=len(gaps),
    )
    return gaps[:max_gaps], stats
