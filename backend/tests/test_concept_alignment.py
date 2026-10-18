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
        rhetorical_type=RhetoricalType.METHOD,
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


def _decision(a_implies_b: bool, b_implies_a: bool) -> SimpleNamespace:
    return SimpleNamespace(
        decision_json=json.dumps({"a_implies_b": a_implies_b, "b_implies_a": b_implies_a, "rationale": "test"})
    )


def _judge_by_text(rules: dict[frozenset, tuple[bool, bool, str]]) -> MagicMock:
    """Judge whose answer depends on the mention texts of the pair.

    `rules[frozenset({text_x, text_y})] = (x_implies_y, y_implies_x, x_text)` where the
    flags are expressed for the order (x_text, other); they are flipped when the agent
    presents the pair in the opposite order.
    """

    def side_effect(**kwargs) -> SimpleNamespace:
        a, b = kwargs["mention_a_text"], kwargs["mention_b_text"]
        x_implies_y, y_implies_x, x_text = rules[frozenset({a, b})]
        if a == x_text:
            return _decision(x_implies_y, y_implies_x)
        return _decision(y_implies_x, x_implies_y)

    return MagicMock(side_effect=side_effect)


class FakeEmbedder:
    def __init__(self, vector_by_definition: dict[str, list[float]]) -> None:
        self.enabled = True
        self._vector_by_definition = vector_by_definition

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_by_definition[text] for text in texts]


async def test_exact_string_match_merges_without_judge_call() -> None:
    claims = [
        _claim("p1", "We propose BERT.", "BERT", "Method"),
        _claim("p2", "BERT is widely used.", "bert", "Method"),  # same text, different case
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.singleton_definer = _singleton_definer({"BERT": "A transformer LM.", "bert": "A transformer LM."})
    agent.entailment_judge = MagicMock()

    updated_claims, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 1
    assert len(concepts[0].member_mentions) == 2
    assert agent.entailment_judge.call_count == 0
    assert updated_claims[0].entities[0].concept_id == concepts[0].concept_id
    assert updated_claims[1].entities[0].concept_id == concepts[0].concept_id


async def test_different_entity_types_are_never_compared() -> None:
    claims = [
        _claim("p1", "We study retrieval.", "retrieval", "Task"),
        _claim("p1", "Reports accuracy.", "accuracy", "Metric"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.singleton_definer = _singleton_definer({"retrieval": "A task.", "accuracy": "A metric."})
    agent.entailment_judge = MagicMock()

    _, concepts = await agent.forward(papers=[_paper("p1")], claims=claims)

    assert len(concepts) == 2
    assert agent.entailment_judge.call_count == 0


async def test_entity_types_outside_p3_scope_are_left_untouched() -> None:
    claims = [
        _claim("p1", "Evaluated on GLUE.", "GLUE", "Material"),
        _claim("p1", "A generic term.", "approach", "Generic"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.singleton_definer = _singleton_definer({})

    updated_claims, concepts = await agent.forward(papers=[_paper("p1")], claims=claims)

    assert concepts == []
    assert all(entity.concept_id is None for claim in updated_claims for entity in claim.entities)


async def test_low_embedding_similarity_skips_judge_call() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.0, 1.0]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.entailment_judge = MagicMock()

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    assert agent.entailment_judge.call_count == 0


async def test_high_similarity_candidate_merges_when_both_directions_hold() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.entailment_judge = MagicMock(return_value=_decision(True, True))

    updated_claims, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert agent.entailment_judge.call_count == 1
    assert len(concepts) == 1
    assert updated_claims[0].entities[0].concept_id == updated_claims[1].entities[0].concept_id


async def test_high_similarity_candidate_stays_separate_when_no_entailment() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.entailment_judge = MagicMock(return_value=_decision(False, False))

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    assert all(concept.parent_concept_ids == [] for concept in concepts)


async def test_judge_sees_entity_type_and_definitions() -> None:
    claims = [
        _claim("p1", "We study approach A.", "approach-A", "Task"),
        _claim("p2", "We study approach B.", "approach-B", "Task"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.entailment_judge = MagicMock(return_value=_decision(False, False))

    await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    kwargs = agent.entailment_judge.call_args.kwargs
    assert kwargs["entity_type"] == "Task"
    assert kwargs["mention_a_definition"] == "Definition A"
    assert kwargs["mention_b_definition"] == "Definition B"


async def test_a_narrower_than_b_makes_b_the_parent() -> None:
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
    # Mention A (network embedding) implies B (representation learning); not the reverse.
    agent.entailment_judge = MagicMock(return_value=_decision(True, False))

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert len(concepts) == 2
    parent = next(c for c in concepts if c.member_mentions[0].text == "representation learning")
    child = next(c for c in concepts if c.member_mentions[0].text == "network embedding")
    assert parent.parent_concept_ids == []
    assert child.parent_concept_ids == [parent.concept_id]


async def test_b_narrower_than_a_makes_a_the_parent() -> None:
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
    agent.entailment_judge = MagicMock(return_value=_decision(False, True))

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    parent = next(c for c in concepts if c.member_mentions[0].text == "representation learning")
    child = next(c for c in concepts if c.member_mentions[0].text == "network embedding")
    assert parent.parent_concept_ids == []
    assert child.parent_concept_ids == [parent.concept_id]


async def test_a_concept_can_have_two_parents() -> None:
    claims = [
        _claim("p1", "We study graph learning.", "graph learning", "Task"),
        _claim("p2", "We study representation learning.", "representation learning", "Task"),
        _claim("p3", "We study graph embedding.", "graph embedding", "Task"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder(
            {"Def graph.": [1.0, 0.0], "Def repr.": [0.99, 0.01], "Def embedding.": [0.98, 0.02]}
        )
    )
    agent.singleton_definer = _singleton_definer(
        {
            "graph learning": "Def graph.",
            "representation learning": "Def repr.",
            "graph embedding": "Def embedding.",
        }
    )
    agent.entailment_judge = _judge_by_text(
        {
            frozenset({"graph embedding", "graph learning"}): (True, False, "graph embedding"),
            frozenset({"graph embedding", "representation learning"}): (True, False, "graph embedding"),
            frozenset({"graph learning", "representation learning"}): (False, False, "graph learning"),
        }
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2"), _paper("p3")], claims=claims)

    child = next(c for c in concepts if c.member_mentions[0].text == "graph embedding")
    parent_ids = {c.concept_id for c in concepts if c.member_mentions[0].text != "graph embedding"}
    assert set(child.parent_concept_ids) == parent_ids
    assert len(child.parent_concept_ids) == 2


async def test_hierarchy_cycle_is_broken_by_dropping_one_edge() -> None:
    claims = [
        _claim("p1", "We study task X.", "task X", "Task"),
        _claim("p2", "We study task Y.", "task Y", "Task"),
        _claim("p3", "We study task Z.", "task Z", "Task"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Def X.": [1.0, 0.0], "Def Y.": [0.99, 0.01], "Def Z.": [0.98, 0.02]})
    )
    agent.singleton_definer = _singleton_definer({"task X": "Def X.", "task Y": "Def Y.", "task Z": "Def Z."})
    # X child of Y, Y child of Z, Z child of X: a directed cycle.
    agent.entailment_judge = _judge_by_text(
        {
            frozenset({"task X", "task Y"}): (True, False, "task X"),
            frozenset({"task Y", "task Z"}): (True, False, "task Y"),
            frozenset({"task X", "task Z"}): (True, False, "task Z"),
        }
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2"), _paper("p3")], claims=claims)

    assert len(concepts) == 3
    assert sum(len(c.parent_concept_ids) for c in concepts) == 2  # 3 edges, 1 dropped


async def test_complete_link_does_not_chain_a_b_c_without_a_c() -> None:
    claims = [
        _claim("p1", "We use A.", "method-A", "Method"),
        _claim("p2", "We use B.", "method-B", "Method"),
        _claim("p3", "We use C.", "method-C", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Def A.": [1.0, 0.0], "Def B.": [0.99, 0.01], "Def C.": [0.98, 0.02]})
    )
    agent.singleton_definer = _singleton_definer({"method-A": "Def A.", "method-B": "Def B.", "method-C": "Def C."})
    agent.entailment_judge = _judge_by_text(
        {
            frozenset({"method-A", "method-B"}): (True, True, "method-A"),
            frozenset({"method-B", "method-C"}): (True, True, "method-B"),
            frozenset({"method-A", "method-C"}): (False, False, "method-A"),
        }
    )

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2"), _paper("p3")], claims=claims)

    sizes = sorted(len(c.member_mentions) for c in concepts)
    assert sizes == [1, 2]  # the weaker of A~B / B~C merges; C (or A) stays apart


async def test_unparseable_judge_answer_never_merges() -> None:
    claims = [
        _claim("p1", "We use approach A.", "approach-A", "Method"),
        _claim("p2", "We use approach B.", "approach-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(
        embedder=FakeEmbedder({"Definition A": [1.0, 0.0], "Definition B": [0.99, 0.01]})
    )
    agent.singleton_definer = _singleton_definer({"approach-A": "Definition A", "approach-B": "Definition B"})
    agent.entailment_judge = MagicMock(return_value=SimpleNamespace(decision_json="not json"))

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert agent.entailment_judge.call_count == 2  # one retry
    assert len(concepts) == 2


async def test_batch_singleton_definer_called_once_with_all_entities() -> None:
    claims = [
        _claim("p1", "Method A is good.", "Method-A", "Method"),
        _claim("p1", "Method B is better.", "Method-B", "Method"),
        _claim("p2", "Task D is used.", "Task-D", "Task"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.entailment_judge = MagicMock(return_value=_decision(False, False))
    mock_definer = _singleton_definer({
        "Method-A": "Def A",
        "Method-B": "Def B",
        "Task-D": "Def D",
    })
    agent.singleton_definer = mock_definer

    _, concepts = await agent.forward(papers=[_paper("p1"), _paper("p2")], claims=claims)

    assert mock_definer.call_count == 1
    call_args = mock_definer.call_args[1]
    entities_payload = json.loads(call_args["entities_json"])
    assert len(entities_payload) == 3
    assert {e["entity_text"] for e in entities_payload} == {"Method-A", "Method-B", "Task-D"}
    assert {e["id"] for e in entities_payload} == {0, 1, 2}


async def test_batch_singleton_definer_retries_and_succeeds() -> None:
    claims = [
        _claim("p1", "Method A.", "Method-A", "Method"),
        _claim("p2", "Method B.", "Method-B", "Method"),
    ]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.entailment_judge = MagicMock(return_value=_decision(False, False))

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


async def test_singleton_definitions_are_requested_in_bounded_batches() -> None:
    claims = [_claim(f"p{i}", f"Method {i}.", f"Method-{i}", "Method") for i in range(120)]
    agent = ConceptAlignmentAgent(embedder=None)
    agent.entailment_judge = MagicMock(return_value=_decision(False, False))
    mock_definer = _singleton_definer({})
    agent.singleton_definer = mock_definer

    _, concepts = await agent.forward(papers=[], claims=claims)

    assert mock_definer.call_count == 3  # 50 + 50 + 20
    sizes = [len(json.loads(call.kwargs["entities_json"])) for call in mock_definer.call_args_list]
    assert sizes == [50, 50, 20]
    assert len(concepts) == 120
