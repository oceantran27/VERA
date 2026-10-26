from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import (
    CanonicalConcept,
    Claim,
    EntityMention,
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


def test_report_saved_before_the_graph_and_verification_fields_were_removed_still_loads() -> None:
    from app.models import ResearchReport

    report = ResearchReport.model_validate(
        {
            "question": "q",
            "papers": [],
            "synthesis": {"open_gaps": []},
            "related_work_markdown": "x",
            "edges": [{"edge_id": "e", "relation": "SUPPORTS"}],
            "consistency_report": {"is_consistent": True, "violations": []},
            "citation_verification": {"verifications": [], "citation_precision": 0.9, "citation_recall": 0.8},
        }
    )

    assert not hasattr(report, "citation_verification") and not hasattr(report, "edges")
