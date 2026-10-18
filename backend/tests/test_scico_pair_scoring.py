from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.models import Claim, EntityMention, Paper, RhetoricalType
from app.services.pipeline import ConceptAlignmentAgent
from app.services.scico_service import (
    PairScores,
    SciCoPairScorer,
    build_context_window,
    combine_orders,
    mark_mention,
    window_for,
)

pytestmark = pytest.mark.anyio


# --- pure helpers -----------------------------------------------------------------------


def test_mark_mention_wraps_first_occurrence_and_keeps_context_casing() -> None:
    marked = mark_mention("We train a Convolutional Neural Network for images.", "convolutional neural network")

    assert marked == "We train a <m> Convolutional Neural Network </m> for images."


def test_mark_mention_returns_none_when_mention_is_absent_or_empty() -> None:
    assert mark_mention("Nothing here.", "BERT") is None
    assert mark_mention("Nothing here.", "  ") is None


_ABSTRACT = "We study BERT. BERT is a model. It improves parsing. Results are strong."


def _span(text: str, sentence_start: int = 0) -> tuple[int, int]:
    start = _ABSTRACT.index(text, sentence_start)
    return start, start + len(text)


def test_build_context_window_takes_the_sentence_before_and_after_and_marks_only_the_target() -> None:
    # The second "BERT" is in sentence 2; sentence 1 also contains the string and must stay unmarked.
    span = _span("BERT", _ABSTRACT.index("BERT is"))

    assert build_context_window(_ABSTRACT, span) == (
        "We study BERT. <m> BERT </m> is a model. It improves parsing."
    )


def test_build_context_window_is_cut_not_shifted_at_the_abstract_edges() -> None:
    first = build_context_window(_ABSTRACT, _span("We study"))
    last = build_context_window(_ABSTRACT, _span("strong"))

    assert first == "<m> We study </m> BERT. BERT is a model."
    assert last == "It improves parsing. Results are <m> strong </m>."


def test_build_context_window_handles_a_one_sentence_abstract_and_rejects_cross_sentence_spans() -> None:
    single = "Only one sentence about BERT."
    start = single.index("BERT")

    assert build_context_window(single, (start, start + 4)) == "Only one sentence about <m> BERT </m>."
    assert build_context_window(_ABSTRACT, (_ABSTRACT.index("BERT."), _ABSTRACT.index("BERT is") + 2)) is None


@pytest.mark.parametrize("length, expected", [(1, 64), (37, 64), (64, 64), (65, 128), (200, 256), (600, 512)])
def test_window_for_rounds_up_to_multiples_of_64_and_caps_at_512(length: int, expected: int) -> None:
    assert window_for(length) == expected


def test_combine_orders_maps_roles_across_the_two_input_orders() -> None:
    # (A, B): m1=A is parent with 0.6. (B, A): m2=A so m1=B is child with 0.6 -> A is the parent in both.
    scores = combine_orders([0.1, 0.2, 0.6, 0.1], [0.1, 0.2, 0.1, 0.6])

    assert scores.a_parent == pytest.approx(0.6)
    assert scores.b_parent == pytest.approx(0.1)
    assert scores.same == pytest.approx(0.2)
    assert scores.not_related == pytest.approx(0.1)


def test_decide_prefers_the_stronger_signal_and_reports_the_broader_side() -> None:
    assert PairScores(0.1, 0.8, 0.05, 0.05).decide(0.5, 0.5) == ("SAME_CONCEPT", None, 0.8)
    assert PairScores(0.1, 0.0, 0.1, 0.7).decide(0.5, 0.5) == ("PARENT_CHILD", "B", 0.7)
    assert PairScores(0.1, 0.0, 0.8, 0.1).decide(0.5, 0.5) == ("PARENT_CHILD", "A", 0.8)
    assert PairScores(0.9, 0.05, 0.03, 0.02).decide(0.5, 0.5)[0] == "NO_RELATION"
    # Both clear their thresholds: the larger probability wins.
    assert PairScores(0.0, 0.6, 0.7, 0.0).decide(0.5, 0.5)[0] == "PARENT_CHILD"
    assert PairScores(0.0, 0.7, 0.6, 0.0).decide(0.5, 0.5)[0] == "SAME_CONCEPT"


def test_scorer_scores_both_orders_and_keeps_pair_order(monkeypatch: pytest.MonkeyPatch) -> None:
    scorer = SciCoPairScorer("local-dummy")
    monkeypatch.setattr(scorer, "_load", lambda: None)

    def fake_probabilities(texts: list[str]) -> list[list[float]]:
        # Texts starting with "X" put the broader concept first: m1 is the parent; otherwise m1 is the child.
        return [[0.0, 0.0, 1.0, 0.0] if t.startswith("X") else [0.0, 0.0, 0.0, 1.0] for t in texts]

    monkeypatch.setattr(scorer, "_probabilities", fake_probabilities)

    scores = scorer.score_pairs([("X1", "Y1"), ("X2", "Y2")])

    assert [s.a_parent for s in scores] == [1.0, 1.0]
    assert [s.b_parent for s in scores] == [0.0, 0.0]
    assert scorer.score_pairs([]) == []


def test_scorer_raw_scores_expose_each_order_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    scorer = SciCoPairScorer("local-dummy", adaptive_window=False)
    monkeypatch.setattr(scorer, "_load", lambda: None)
    monkeypatch.setattr(
        scorer, "_probabilities", lambda texts: [[0.0, 0.0, 1.0, 0.0] if t.startswith("X") else [0.0, 0.0, 0.0, 1.0] for t in texts]
    )

    raw = scorer.score_pairs_raw([("X1", "Y1")])

    assert raw == [([0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])]
    assert scorer.adaptive_window is False
    assert scorer.score_pairs_raw([]) == []


def test_scorer_requires_a_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # SciCo is the default model now, so the "no model configured" case is SCICO_PAIR_MODEL set to "".
    monkeypatch.setattr(
        "app.services.scico_service.get_settings",
        lambda: SimpleNamespace(scico_pair_model="", scico_batch_size=16, encoder_device="cpu"),
    )
    with pytest.raises(RuntimeError, match="SCICO_PAIR_MODEL"):
        SciCoPairScorer(model_name_or_path=None)


# --- ConceptAlignmentAgent with the SciCo scorer ---------------------------------------


def _papers_for(claims: list[Claim]) -> list[Paper]:
    """One paper per paper_id whose abstract is its claim sentences (P1 Invariant: claims and mention spans
    are slices of the abstract; `span` is abstract-relative)."""
    abstracts: dict[str, str] = {}
    for claim in claims:
        abstracts[claim.paper_id] = f"{abstracts[claim.paper_id]} {claim.text}" if claim.paper_id in abstracts else claim.text
    return [Paper(id=paper_id, title="T", abstract=abstract, source="arxiv") for paper_id, abstract in abstracts.items()]


def _claim(
    paper_id: str, entity_text: str, entity_type: str = "Method", text: str | None = None, offset: int = 0
) -> Claim:
    """`offset` is where the claim starts in its abstract (use it for a claim that is not the first sentence)."""
    text = text if text is not None else f"We rely on {entity_text} throughout."
    start = max(text.find(entity_text), 0) + offset  # an absent mention gets a span that does not match
    return Claim(
        paper_id=paper_id,
        text=text,
        rhetorical_type=RhetoricalType.METHOD,
        entities=[EntityMention(text=entity_text, entity_type=entity_type, span=(start, start + len(entity_text)))],
    )


def _singleton_definer() -> MagicMock:
    def side_effect(entities_json: str) -> SimpleNamespace:
        items = json.loads(entities_json)
        definitions = [{"id": i["id"], "definition": f"Definition of {i['entity_text']}"} for i in items]
        return SimpleNamespace(definitions_json=json.dumps({"definitions": definitions}))

    return MagicMock(side_effect=side_effect)


class FakeScorer:
    """rules[frozenset({text_x, text_y})] = ("same", score) | ("parent", broader_text, score)."""

    def __init__(self, rules: dict[frozenset, tuple]) -> None:
        self.rules = rules
        self.calls: list[list[tuple[str, str]]] = []

    def score_pairs(self, pairs):
        self.calls.append(list(pairs))
        scores = []
        for marked_a, marked_b in pairs:
            text_a = re.search(r"<m> (.*?) </m>", marked_a).group(1)
            text_b = re.search(r"<m> (.*?) </m>", marked_b).group(1)
            kind, *rest = self.rules.get(frozenset({text_a, text_b}), ("none",))
            if kind == "same":
                scores.append(PairScores(not_related=0.05, same=rest[0], a_parent=0.0, b_parent=0.0))
            elif kind == "parent":
                broader, score = rest
                scores.append(
                    PairScores(
                        not_related=1 - score,
                        same=0.0,
                        a_parent=score if text_a == broader else 0.0,
                        b_parent=score if text_b == broader else 0.0,
                    )
                )
            else:
                scores.append(PairScores(not_related=1.0, same=0.0, a_parent=0.0, b_parent=0.0))
        return scores


def _agent(rules: dict, linkage: str = "complete", same: float = 0.5, parent: float = 0.5) -> ConceptAlignmentAgent:
    agent = ConceptAlignmentAgent(
        embedder=None, pair_scorer=FakeScorer(rules), same_threshold=same, parent_threshold=parent, linkage=linkage
    )
    agent.singleton_definer = _singleton_definer()
    agent.entailment_judge = MagicMock()  # the LLM judge must stay unused on the SciCo path
    return agent


def _concept_of(concepts, claims, text: str):
    concept_id = next(
        e.concept_id for claim in claims for e in claim.entities if e.text == text and e.concept_id is not None
    )
    return next(c for c in concepts if c.concept_id == concept_id)


async def test_scico_path_merges_same_concept_pairs_without_the_llm_judge() -> None:
    claims = [_claim("p1", "neural network"), _claim("p2", "neural networks")]
    agent = _agent({frozenset({"neural network", "neural networks"}): ("same", 0.9)})

    updated, concepts = await agent.forward(_papers_for(claims), claims)

    assert len(concepts) == 1
    assert updated[0].entities[0].concept_id == updated[1].entities[0].concept_id == concepts[0].concept_id
    assert agent.entailment_judge.call_count == 0
    first_pair = agent.pair_scorer.calls[0][0]
    assert "<m> neural network </m>" in first_pair[0] or "<m> neural networks </m>" in first_pair[0]


async def test_scico_path_builds_child_to_parent_edges_from_the_broader_side() -> None:
    claims = [_claim("p1", "CNN"), _claim("p2", "neural network")]
    agent = _agent({frozenset({"CNN", "neural network"}): ("parent", "neural network", 0.8)})

    updated, concepts = await agent.forward(_papers_for(claims), claims)

    cnn = _concept_of(concepts, updated, "CNN")
    broad = _concept_of(concepts, updated, "neural network")
    assert cnn.parent_concept_ids == [broad.concept_id]
    assert broad.parent_concept_ids == []


async def test_scico_path_supports_two_parents_for_one_concept() -> None:
    claims = [_claim("p1", "CNN"), _claim("p2", "neural network"), _claim("p3", "image model")]
    agent = _agent(
        {
            frozenset({"CNN", "neural network"}): ("parent", "neural network", 0.9),
            frozenset({"CNN", "image model"}): ("parent", "image model", 0.7),
        }
    )

    updated, concepts = await agent.forward(_papers_for(claims), claims)

    cnn = _concept_of(concepts=concepts, claims=updated, text="CNN")
    assert len(cnn.parent_concept_ids) == 2
    assert cnn.parent_concept_ids[0] == _concept_of(concepts, updated, "neural network").concept_id  # best score first


async def test_scico_path_breaks_a_cycle_at_the_lowest_probability_edge() -> None:
    claims = [_claim("p1", "alpha"), _claim("p2", "beta"), _claim("p3", "gamma")]
    agent = _agent(
        {
            frozenset({"alpha", "beta"}): ("parent", "beta", 0.9),  # alpha child of beta
            frozenset({"beta", "gamma"}): ("parent", "gamma", 0.8),  # beta child of gamma
            frozenset({"gamma", "alpha"}): ("parent", "alpha", 0.6),  # gamma child of alpha: closes the cycle
        }
    )

    updated, concepts = await agent.forward(_papers_for(claims), claims)

    alpha, beta, gamma = (_concept_of(concepts, updated, t) for t in ("alpha", "beta", "gamma"))
    assert alpha.parent_concept_ids == [beta.concept_id]
    assert beta.parent_concept_ids == [gamma.concept_id]
    assert gamma.parent_concept_ids == []


async def test_linkage_decides_whether_a_chain_of_same_pairs_becomes_one_concept() -> None:
    claims = [_claim("p1", "aa"), _claim("p2", "bb"), _claim("p3", "cc")]
    rules = {
        frozenset({"aa", "bb"}): ("same", 0.9),
        frozenset({"bb", "cc"}): ("same", 0.9),  # aa~cc was never judged SAME
    }

    _, complete = await _agent(rules, linkage="complete", same=0.4).forward(_papers_for(claims), claims)
    _, average = await _agent(rules, linkage="average", same=0.4).forward(_papers_for(claims), claims)

    assert sorted(len(c.member_mentions) for c in complete) == [1, 2]  # no chaining
    assert [len(c.member_mentions) for c in average] == [3]  # mean(0.9, 0.0) = 0.45 >= 0.4


async def test_pairs_whose_mention_is_not_in_its_context_are_skipped() -> None:
    claims = [_claim("p1", "BERT", text="An unrelated sentence."), _claim("p2", "bert model")]
    agent = _agent({frozenset({"BERT", "bert model"}): ("same", 0.9)})

    _, concepts = await agent.forward(_papers_for(claims), claims)

    assert len(concepts) == 2
    assert agent.pair_scorer.calls == []  # nothing scorable, so the scorer is never called


async def test_mentions_of_different_types_are_still_never_compared_on_the_scico_path() -> None:
    claims = [_claim("p1", "accuracy", "Metric"), _claim("p2", "classification", "Task")]
    agent = _agent({})

    _, concepts = await agent.forward(_papers_for(claims), claims)

    assert len(concepts) == 2
    assert agent.pair_scorer.calls == []


# --- SciCo-faithful input (DEC-ARCH-09) -------------------------------------------------


async def test_scico_input_is_the_three_sentence_passage_with_an_exact_marker() -> None:
    first = "Deep models are common."
    second = "We rely on BERT throughout."
    third = "Results are strong."
    claims = [
        _claim("p1", "BERT", text=second, offset=len(first) + 1),
        _claim("p2", "CNN", text="A CNN works well."),
    ]
    papers = [
        Paper(id="p1", title="T", abstract=f"{first} {second} {third}", source="arxiv"),
        Paper(id="p2", title="T", abstract="A CNN works well.", source="arxiv"),
    ]
    agent = _agent({})

    await agent.forward(papers, claims)

    passage_a, passage_b = agent.pair_scorer.calls[0][0]
    assert passage_a == f"{first} We rely on <m> BERT </m> throughout. {third}"  # x-1, x, x+1, one marker
    assert passage_b == "A <m> CNN </m> works well."  # a one-sentence abstract is cut, never padded


async def test_scico_input_prefers_occurrences_from_two_different_papers() -> None:
    # "BERT" occurs in p1 and p2, "CNN" occurs in p1 only: the pair must use BERT's p2 occurrence.
    claims = [
        _claim("p1", "BERT", text="p1 uses BERT here."),
        _claim("p2", "BERT", text="p2 also uses BERT."),
        _claim("p1", "CNN", text="p1 uses a CNN here.", offset=len("p1 uses BERT here.") + 1),
    ]
    agent = _agent({})

    await agent.forward(_papers_for(claims), claims)

    passage_a, passage_b = agent.pair_scorer.calls[0][0]
    texts = " | ".join((passage_a, passage_b))
    assert "p2 also uses <m> BERT </m>." in texts
    assert "<m> CNN </m>" in texts


async def test_scico_still_scores_a_pair_whose_mentions_share_a_paper() -> None:
    claims = [
        _claim("p1", "alpha", text="We use alpha."),
        _claim("p1", "beta", text="We use beta.", offset=len("We use alpha.") + 1),
    ]
    agent = _agent({frozenset({"alpha", "beta"}): ("same", 0.9)})

    _, concepts = await agent.forward(_papers_for(claims), claims)

    assert len(agent.pair_scorer.calls[0]) == 1  # same-paper pairs are not filtered
    assert len(concepts) == 1


async def test_scico_skips_pairs_whose_abstract_is_missing() -> None:
    claims = [_claim("p1", "alpha"), _claim("p2", "beta")]
    agent = _agent({frozenset({"alpha", "beta"}): ("same", 0.9)})

    _, concepts = await agent.forward(_papers_for(claims)[:1], claims)  # p2's abstract is unknown

    assert len(concepts) == 2
    assert agent.pair_scorer.calls == []
