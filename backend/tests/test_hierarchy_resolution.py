from __future__ import annotations

from app.models import CanonicalConcept, EntityMention, OpenGapCandidate, SynthesisOutput
from app.services.hierarchy_resolution import filter_valid_open_gaps, is_valid_open_gap


def _concept(definition: str, parent_concept_id: str | None = None) -> CanonicalConcept:
    return CanonicalConcept(
        member_mentions=[EntityMention(text=definition, entity_type="Task", span=(0, len(definition)))],
        definition=definition,
        parent_concept_ids=[parent_concept_id] if parent_concept_id else [],
    )


def test_gap_at_parent_is_invalid_when_child_concept_covers_it() -> None:
    parent = _concept("representation learning")
    child = _concept("network embedding", parent_concept_id=parent.concept_id)

    assert is_valid_open_gap(parent.concept_id, [parent, child]) is False


def test_gap_at_leaf_concept_with_no_children_is_valid() -> None:
    parent = _concept("representation learning")
    child = _concept("network embedding", parent_concept_id=parent.concept_id)

    assert is_valid_open_gap(child.concept_id, [parent, child]) is True


def test_gap_at_concept_with_no_relations_is_valid() -> None:
    solo = _concept("federated learning")
    assert is_valid_open_gap(solo.concept_id, [solo]) is True


def test_filter_valid_open_gaps_drops_fake_gap_and_keeps_real_one() -> None:
    parent = _concept("representation learning")
    child = _concept("network embedding", parent_concept_id=parent.concept_id)
    unrelated = _concept("federated learning")

    synthesis = SynthesisOutput(
        open_gaps=[
            OpenGapCandidate(text="Representation learning is underexplored.", concept_id=parent.concept_id),
            OpenGapCandidate(text="Federated learning privacy guarantees are underexplored.", concept_id=unrelated.concept_id),
            OpenGapCandidate(text="No concept match for this one."),
        ]
    )

    filtered, removed = filter_valid_open_gaps(synthesis, [parent, child, unrelated])

    assert removed == ["Representation learning is underexplored."]
    kept_texts = [gap.text for gap in filtered.open_gaps]
    assert kept_texts == [
        "Federated learning privacy guarantees are underexplored.",
        "No concept match for this one.",
    ]


def test_filter_valid_open_gaps_is_noop_when_nothing_removed() -> None:
    solo = _concept("federated learning")
    synthesis = SynthesisOutput(open_gaps=[OpenGapCandidate(text="A real gap.", concept_id=solo.concept_id)])

    filtered, removed = filter_valid_open_gaps(synthesis, [solo])

    assert removed == []
    assert filtered is synthesis


def test_gap_at_concept_is_invalid_when_it_is_one_of_several_parents() -> None:
    first = _concept("graph learning")
    second = _concept("representation learning")
    child = CanonicalConcept(
        member_mentions=[EntityMention(text="graph embedding", entity_type="Task", span=(0, 15))],
        definition="graph embedding",
        parent_concept_ids=[first.concept_id, second.concept_id],
    )

    assert is_valid_open_gap(first.concept_id, [first, second, child]) is False
    assert is_valid_open_gap(second.concept_id, [first, second, child]) is False
