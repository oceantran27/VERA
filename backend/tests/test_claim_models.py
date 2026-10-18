from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import (
    CanonicalConcept,
    Claim,
    ClaimPair,
    ClaimRelationEnum,
    ClaimRelationPrediction,
    ConsistencyReport,
    EntityMention,
    GraphConsistencyViolation,
    GraphConsistencyViolationType,
    GraphEdge,
    RhetoricalType,
)


def _entity(text: str = "BERT", entity_type: str = "Method") -> EntityMention:
    return EntityMention(text=text, entity_type=entity_type, span=(0, len(text)))


def test_entity_mention_rejects_unknown_entity_type() -> None:
    with pytest.raises(ValidationError):
        EntityMention(text="BERT", entity_type="NotAType", span=(0, 4))


def test_claim_defaults_and_optional_flag() -> None:
    claim = Claim(
        paper_id="p1",
        text="We show that X improves Y.",
        rhetorical_type=RhetoricalType.RESULT,
        entities=[_entity()],
    )

    assert claim.claim_id
    assert claim.entities[0].entity_type == "Method"


def test_claim_id_is_unique_per_instance() -> None:
    claim_a = Claim(paper_id="p1", text="a", rhetorical_type=RhetoricalType.BACKGROUND)
    claim_b = Claim(paper_id="p1", text="b", rhetorical_type=RhetoricalType.BACKGROUND)

    assert claim_a.claim_id != claim_b.claim_id


def test_entity_mention_accepts_all_six_scierc_types() -> None:
    valid_types = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]
    for vtype in valid_types:
        ent = EntityMention(text="Term", entity_type=vtype, span=(0, 4))
        assert ent.entity_type == vtype


def test_entity_mention_rejects_legacy_dataset_type() -> None:
    with pytest.raises(ValidationError):
        EntityMention(text="ImageNet", entity_type="Dataset", span=(0, 8))


@pytest.mark.parametrize(
    "legacy", ["OWN_FINDING", "OWN_METHOD", "BACKGROUND_CLAIM", "LIMITATION", "COMPARISON_TO_PRIOR_WORK"]
)
def test_claim_rejects_legacy_rhetorical_types(legacy: str) -> None:
    with pytest.raises(ValidationError):
        Claim(paper_id="p1", text="text", rhetorical_type=legacy)


def test_canonical_concept_defaults() -> None:
    concept = CanonicalConcept(member_mentions=[_entity()], definition="A transformer-based method.")

    assert concept.concept_id
    assert len(concept.member_mentions) == 1


def test_graph_edge_reuses_claim_relation_enum() -> None:
    edge = GraphEdge(
        source_claim_id="c1",
        target_claim_id="c2",
        relation=ClaimRelationEnum.CONTRADICTS,
        confidence=0.9,
    )

    assert edge.edge_id
    assert edge.relation is ClaimRelationEnum.CONTRADICTS
    assert edge.rationale is None


def test_claim_pair_and_prediction_round_trip() -> None:
    pair = ClaimPair(
        claim_a="X improves Y",
        claim_b="X does not improve Y",
        paper_a_id="p1",
        paper_b_id="p2",
        concept="Y",
    )
    prediction = ClaimRelationPrediction(
        pair=pair,
        predicted_label=ClaimRelationEnum.CONTRADICTS,
        confidence=0.85,
        reasoning="Direct opposite conclusions on the same setup.",
    )

    payload = prediction.model_dump()
    restored = ClaimRelationPrediction.model_validate(payload)

    assert restored.pair.concept == "Y"
    assert restored.predicted_label == ClaimRelationEnum.CONTRADICTS


def test_consistency_report_defaults_to_no_violations() -> None:
    report = ConsistencyReport(is_consistent=True)

    assert report.violations == []


def test_consistency_report_with_violation() -> None:
    violation = GraphConsistencyViolation(
        violation_type=GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE,
        involved_claim_ids=["c1"],
        description="Self-loop edge c1 -> c1.",
    )
    report = ConsistencyReport(is_consistent=False, violations=[violation])

    assert report.violations[0].violation_type == GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE
