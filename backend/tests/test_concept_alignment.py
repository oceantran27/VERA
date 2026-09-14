from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.models import Claim, EntityMention, Paper, RhetoricalType
from app.services.pipeline import ConceptAlignmentAgent

pytestmark = pytest.mark.anyio


def _paper(paper_id: str) -> Paper:
    return Paper(id=paper_id, title="T", abstract="Abstract.", source="arxiv")


def _claim(paper_id: str, text: str, entity_text: str, entity_type: str) -> Claim:
    return Claim(
        paper_id=paper_id,
        text=text,
        rhetorical_type=RhetoricalType.OWN_METHOD,
        entities=[EntityMention(text=entity_text, entity_type=entity_type, span=(0, len(entity_text)))],
    )


def _singleton_definer(definitions_by_text: dict[str, str]) -> MagicMock:
    def side_effect(entities_json: str) -> SimpleNamespace:
        items = json.loads(entities_json)
        res = [
            {
                "id": item["id"],
                "definition": definitions_by_text.get(
                    item["entity_text"], f"Definition for {item['entity_text']}"
                ),
            }
            for item in items
        ]
        return SimpleNamespace(definitions_json=json.dumps({"definitions": res}))

    return MagicMock(side_effect=side_effect)


class FakeEmbedder:
    def __init__(self, vector_by_definition: dict[str, list[float]]) -> None:
        self.enabled = True
        self._vector_by_definition = vector_by_definition

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_by_definition[text] for text in texts]


async def test_exact_string_match_merges_without_relational_call() -> None:
    claims = [
        _claim("p1", "We propose BERT.", "BERT", "Method"),
        _claim("p2", "BERT is widely used.", "bert", "Method"),  # same text, different case
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.singleton_definer = _singleton_definer({"BERT": "A transformer LM.", "bert": "A transformer LM."})
    agent.relational_definer = MagicMock()

    updated_claims, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 1
    assert len(concepts[0].member_mentions) == 2
    assert agent.relational_definer.call_count == 0
    assert updated_claims[0].entities[0].concept_id == concepts[0].concept_id
    assert updated_claims[1].entities[0].concept_id == concepts[0].concept_id


async def test_different_entity_types_are_never_compared() -> None:
    claims = [
        _claim("p1", "Evaluated on GLUE.", "GLUE", "Dataset"),
        _claim("p1", "Reports accuracy.", "accuracy", "Metric"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.singleton_definer = _singleton_definer({"GLUE": "A benchmark.", "accuracy": "A metric."})
    agent.relational_definer = MagicMock()

    _, concepts = await agent.forward(papers=[_paper("p1")], claims=claims)

    assert len(concepts) == 2
    assert agent.relational_definer.call_count == 0


async def test_low_embedding_similarity_skips_relational_call() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.0, 1.0]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.relational_definer = MagicMock()

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    assert agent.relational_definer.call_count == 0


async def test_high_similarity_candidate_merges_when_relational_step_says_so() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.relational_definer = MagicMock(
        return_value=SimpleNamespace(
            decision_json=json.dumps({"verdict": "SAME_CONCEPT", "relation_description": "Same method, renamed."})
        )
    )

    updated_claims, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert agent.relational_definer.call_count == 1
    assert len(concepts) == 1
    assert updated_claims[0].entities[0].concept_id == updated_claims[1].entities[0].concept_id


async def test_high_similarity_candidate_stays_separate_when_relational_step_declines() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.relational_definer = MagicMock(
        return_value=SimpleNamespace(
            decision_json=json.dumps({"verdict": "UNRELATED", "relation_description": "Superficially similar only."})
        )
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2


async def test_a_subsumes_b_sets_parent_concept_id() -> None:
    claims = [
        _claim("p1", "We study representation learning broadly.", "representation learning", "Task"),
        _claim("p2", "We study network embedding specifically.", "network embedding", "Task"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Broad definition.": [1.0, 0.0], "Narrow definition.": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer(
        {"representation learning": "Broad definition.", "network embedding": "Narrow definition."}
    )
    agent.relational_definer = MagicMock(
        return_value=SimpleNamespace(
            decision_json=json.dumps(
                {"verdict": "A_SUBSUMES_B", "relation_description": "Network embedding is a specific instance."}
            )
        )
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    parent = next(c for c in concepts if c.parent_concept_id is None)
    child = next(c for c in concepts if c.parent_concept_id is not None)
    assert child.parent_concept_id == parent.concept_id


async def test_b_subsumes_a_sets_parent_concept_id_on_first_mention() -> None:
    claims = [
        _claim("p1", "We study network embedding specifically.", "network embedding", "Task"),
        _claim("p2", "We study representation learning broadly.", "representation learning", "Task"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Narrow definition.": [0.99, 0.01], "Broad definition.": [1.0, 0.0]})
    )
    agent.singleton_definer = _singleton_definer(
        {"network embedding": "Narrow definition.", "representation learning": "Broad definition."}
    )
    agent.relational_definer = MagicMock(
        return_value=SimpleNamespace(
            decision_json=json.dumps(
                {"verdict": "B_SUBSUMES_A", "relation_description": "Representation learning is broader."}
            )
        )
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    parent = next(c for c in concepts if c.parent_concept_id is None)
    child = next(c for c in concepts if c.parent_concept_id is not None)
    assert child.parent_concept_id == parent.concept_id


async def test_batch_singleton_definer_called_once_with_all_entities() -> None:
    claims = [
        _claim("p1", "Method A is good.", "Method-A", "Method"),
        _claim("p1", "Method B is better.", "Method-B", "Method"),
        _claim("p2", "Dataset D is used.", "Dataset-D", "Dataset"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    mock_definer = _singleton_definer({
        "Method-A": "Def A",
        "Method-B": "Def B",
        "Dataset-D": "Def D",
    })
    agent.singleton_definer = mock_definer

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert mock_definer.call_count == 1
    call_args = mock_definer.call_args[1]
    entities_payload = json.loads(call_args["entities_json"])
    assert len(entities_payload) == 3
    assert {e["entity_text"] for e in entities_payload} == {"Method-A", "Method-B", "Dataset-D"}
    assert {e["id"] for e in entities_payload} == {0, 1, 2}


async def test_batch_singleton_definer_retries_and_succeeds() -> None:
    claims = [
        _claim("p1", "Method A.", "Method-A", "Method"),
        _claim("p2", "Method B.", "Method-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)

    attempt_counter = 0

    def flawed_definer(entities_json: str) -> SimpleNamespace:
        nonlocal attempt_counter
        attempt_counter += 1
        if attempt_counter == 1:
            # First attempt: omitted ID 1
            return SimpleNamespace(definitions_json=json.dumps({
                "definitions": [{"id": 0, "definition": "Def A"}]
            }))
        # Second attempt: returns both
        return SimpleNamespace(definitions_json=json.dumps({
            "definitions": [
                {"id": 0, "definition": "Def A"},
                {"id": 1, "definition": "Def B"},
            ]
        }))

    agent.singleton_definer = MagicMock(side_effect=flawed_definer)

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert agent.singleton_definer.call_count == 2
    assert len(concepts) == 2


async def test_batch_singleton_definer_hard_fails_after_two_attempts() -> None:
    claims = [
        _claim("p1", "Method A.", "Method-A", "Method"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)

    # Definer that returns invalid / empty JSON
    agent.singleton_definer = MagicMock(return_value=SimpleNamespace(definitions_json="invalid json"))

    with pytest.raises(RuntimeError, match="Batch Singleton Definition failed after 2 attempts"):
        await agent.forward(papers=[_paper("p1")], claims=claims)

    assert agent.singleton_definer.call_count == 2

