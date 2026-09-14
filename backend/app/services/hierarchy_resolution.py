"""RQ1 Sprint 6: Hierarchy Resolution — real gap vs. fake gap (rq1_spec.md §8.4).

Pure rule-based, no LLM calls: reuses the parent_concept_id already resolved by
ConceptAlignmentAgent's relational-definition step (Sprint 4). GAP is a
detect-the-absence problem, not a pairwise label — an `open_gap` candidate at a given
concept is only real if no more specific child concept in the graph already covers it.
"""

from __future__ import annotations

from app.models import CanonicalConcept, SynthesisOutput


def is_valid_open_gap(concept_id: str, concepts: list[CanonicalConcept]) -> bool:
    """False if some concept in `concepts` is a child (parent_concept_id == concept_id)
    of the given concept — a more specific concept already covers this gap.
    """

    return not any(concept.parent_concept_id == concept_id for concept in concepts)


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
