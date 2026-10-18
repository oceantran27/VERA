from __future__ import annotations

from app.models import CanonicalConcept, EntityMention, OpenGapCandidate, SynthesisOutput
import pytest

from app.services.hierarchy_resolution import (
    agglomerative_clusters,
    build_concept_dag,
    complete_link_clusters,
    entailment_verdict,
    filter_valid_open_gaps,
    is_valid_open_gap,
)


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


def test_entailment_verdict_covers_all_four_flag_combinations() -> None:
    assert entailment_verdict(True, True) == ("SAME_CONCEPT", None)
    assert entailment_verdict(True, False) == ("PARENT_CHILD", "B")  # A narrower, B is the parent
    assert entailment_verdict(False, True) == ("PARENT_CHILD", "A")
    assert entailment_verdict(False, False) == ("NO_RELATION", None)


def test_complete_link_merges_a_full_clique() -> None:
    same = {frozenset("ab"): 0.9, frozenset("bc"): 0.8, frozenset("ac"): 0.7}
    assert complete_link_clusters(["a", "b", "c"], same) == [["a", "b", "c"]]


def test_complete_link_does_not_chain_without_the_missing_pair() -> None:
    same = {frozenset("ab"): 0.9, frozenset("bc"): 0.8}  # a~c never judged SAME
    assert complete_link_clusters(["a", "b", "c"], same) == [["a", "b"], ["c"]]


def test_complete_link_keeps_unpaired_keys_as_singletons_in_input_order() -> None:
    assert complete_link_clusters(["x", "y", "z"], {}) == [["x"], ["y"], ["z"]]


def test_dag_drops_self_loops_and_orders_parents_by_score() -> None:
    parents, warnings = build_concept_dag([("c", "c", 0.9), ("c", "p1", 0.6), ("c", "p2", 0.8)])
    assert parents == {"c": ["p2", "p1"]}
    assert warnings == []


def test_dag_breaks_a_cycle_at_its_weakest_edge_and_warns() -> None:
    parents, warnings = build_concept_dag([("x", "y", 0.9), ("y", "z", 0.8), ("z", "x", 0.5)])
    assert parents == {"x": ["y"], "y": ["z"]}
    assert len(warnings) == 1 and "z" in warnings[0]


def test_dag_removes_two_way_contradiction_by_keeping_the_stronger_edge() -> None:
    parents, warnings = build_concept_dag([("a", "b", 0.9), ("b", "a", 0.4)])
    assert parents == {"a": ["b"]}
    assert len(warnings) == 1


# --- agglomerative_clusters (SciCo-scored pairs) ---


def test_agglomerative_complete_link_does_not_chain() -> None:
    scores = {frozenset({"a", "b"}): 0.9, frozenset({"b", "c"}): 0.9}

    assert agglomerative_clusters(["a", "b", "c"], scores, 0.5, "complete") == [["a", "b"], ["c"]]


def test_agglomerative_average_link_merges_a_chain_when_the_mean_clears_the_threshold() -> None:
    scores = {frozenset({"a", "b"}): 0.9, frozenset({"b", "c"}): 0.9}

    assert agglomerative_clusters(["a", "b", "c"], scores, 0.4, "average") == [["a", "b", "c"]]
    assert agglomerative_clusters(["a", "b", "c"], scores, 0.5, "average") == [["a", "b"], ["c"]]


def test_agglomerative_merges_fully_connected_groups_under_complete_link() -> None:
    scores = {frozenset({"a", "b"}): 0.8, frozenset({"b", "c"}): 0.7, frozenset({"a", "c"}): 0.6}

    assert agglomerative_clusters(["a", "b", "c"], scores, 0.5, "complete") == [["a", "b", "c"]]


def test_agglomerative_without_scores_keeps_every_key_alone_in_input_order() -> None:
    assert agglomerative_clusters(["x", "y"], {}, 0.5) == [["x"], ["y"]]


def test_agglomerative_is_deterministic_on_ties() -> None:
    scores = {frozenset({"a", "b"}): 0.8, frozenset({"c", "d"}): 0.8}

    first = agglomerative_clusters(["a", "b", "c", "d"], scores, 0.5)

    assert first == [["a", "b"], ["c", "d"]]
    assert first == agglomerative_clusters(["a", "b", "c", "d"], scores, 0.5)


def test_agglomerative_rejects_an_unknown_linkage() -> None:
    with pytest.raises(ValueError):
        agglomerative_clusters(["a"], {}, 0.5, "single")
