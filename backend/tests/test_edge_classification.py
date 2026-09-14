from __future__ import annotations

from typing import Optional
from unittest.mock import AsyncMock

import pytest

from app.models import Claim, ClaimRelationEnum, ClaimRelationPrediction, EntityMention, RhetoricalType
from app.services.pipeline import EdgeClassificationAgent, _generate_candidate_pairs

pytestmark = pytest.mark.anyio


def _claim(paper_id: str, text: str, rhetorical_type: RhetoricalType, concept_id: Optional[str] = None) -> Claim:
    entities = [EntityMention(text=text, entity_type="Method", span=(0, len(text)), concept_id=concept_id)] if concept_id else []
    return Claim(paper_id=paper_id, text=text, rhetorical_type=rhetorical_type, entities=entities)


def test_candidate_pairs_require_shared_concept() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id=None)
    claim_b = _claim("p2", "Claim B", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    assert _generate_candidate_pairs([claim_a, claim_b]) == []


def test_candidate_pairs_exclude_same_paper() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p1", "Claim B", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    assert _generate_candidate_pairs([claim_a, claim_b]) == []


def test_candidate_pairs_exclude_background_claim() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.BACKGROUND_CLAIM, concept_id="concept-1")
    assert _generate_candidate_pairs([claim_a, claim_b]) == []


def test_candidate_pairs_allow_own_finding_with_limitation() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.LIMITATION, concept_id="concept-1")

    candidates = _generate_candidate_pairs([claim_a, claim_b])

    assert len(candidates) == 1
    pair, source_id, target_id = candidates[0]
    assert source_id == claim_a.claim_id
    assert target_id == claim_b.claim_id
    assert pair.concept == "concept-1"


def test_candidate_pairs_reject_incompatible_types() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.OWN_METHOD, concept_id="concept-1")
    assert _generate_candidate_pairs([claim_a, claim_b]) == []


async def test_edge_agent_skips_unrelated_predictions() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    pair, _, _ = _generate_candidate_pairs([claim_a, claim_b])[0]

    classifier = AsyncMock()
    classifier.classify.return_value = ClaimRelationPrediction(
        pair=pair, predicted_label=ClaimRelationEnum.UNRELATED, confidence=0.9, reasoning="no real relation"
    )
    agent = EdgeClassificationAgent(classifier=classifier)

    edges, report = await agent.run([claim_a, claim_b])

    assert edges == []
    assert report.is_consistent


async def test_edge_agent_builds_edge_for_non_unrelated_prediction() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    pair, _, _ = _generate_candidate_pairs([claim_a, claim_b])[0]

    classifier = AsyncMock()
    classifier.classify.return_value = ClaimRelationPrediction(
        pair=pair, predicted_label=ClaimRelationEnum.SUPPORTS, confidence=0.9, reasoning="consistent finding"
    )
    agent = EdgeClassificationAgent(classifier=classifier)

    edges, report = await agent.run([claim_a, claim_b])

    assert len(edges) == 1
    assert edges[0].source_claim_id == claim_a.claim_id
    assert edges[0].target_claim_id == claim_b.claim_id
    assert edges[0].relation == ClaimRelationEnum.SUPPORTS


async def test_edge_agent_isolates_per_pair_classification_failure() -> None:
    claim_a = _claim("p1", "Claim A", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_b = _claim("p2", "Claim B", RhetoricalType.OWN_FINDING, concept_id="concept-1")
    claim_c = _claim("p3", "Claim C", RhetoricalType.OWN_FINDING, concept_id="concept-1")

    async def side_effect(pair):
        if pair.paper_b_id == "p2":
            raise ValueError("classifier timeout")
        return ClaimRelationPrediction(
            pair=pair, predicted_label=ClaimRelationEnum.SUPPORTS, confidence=0.9, reasoning="ok"
        )

    classifier = AsyncMock()
    classifier.classify.side_effect = side_effect
    agent = EdgeClassificationAgent(classifier=classifier)

    edges, report = await agent.run([claim_a, claim_b, claim_c])

    # (claim_a, claim_b) fails and is skipped; the other two candidate pairs still succeed.
    assert len(edges) == 2
