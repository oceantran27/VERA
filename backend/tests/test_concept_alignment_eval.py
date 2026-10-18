from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.pipeline import ConceptAlignmentAgent, _ENTAILMENT_FEWSHOT_CASES, _entailment_demos
from app.services.scico_service import PairScores
from eval_concept_alignment import (
    CachingScorer,
    always_no_relation_floor,
    bcubed,
    bootstrap_macro_f1,
    derive_pair_labels,
    edge_metrics,
    embedding_only_predictions,
    gold_clusters,
    ocg0_diagnostic,
    pair_metrics,
    predictions_from_scores,
    score_gold_pairs,
    tune_embedding_threshold,
    tune_thresholds,
)


def _pair(label: str, parent: str | None = None, a: str = "x", b: str = "y", entity_type: str = "Method") -> dict:
    return {
        "gold_verdict": label,
        "parent": parent,
        "entity_type": entity_type,
        "run_id": "Q01",
        "mention_a": {"text": a},
        "mention_b": {"text": b},
    }


def _key(text: str, entity_type: str = "Method") -> tuple[str, str]:
    return (entity_type, text.lower())


def test_pair_metrics_perfect_prediction() -> None:
    gold = [_pair("SAME_CONCEPT"), _pair("PARENT_CHILD", "A"), _pair("NO_RELATION")]
    preds = [("SAME_CONCEPT", None), ("PARENT_CHILD", "A"), ("NO_RELATION", None)]

    result = pair_metrics(gold, preds)

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["direction_accuracy"] == 1.0


def test_pair_metrics_scores_direction_only_when_both_say_parent_child() -> None:
    gold = [_pair("PARENT_CHILD", "A"), _pair("PARENT_CHILD", "B"), _pair("PARENT_CHILD", "A")]
    preds = [("PARENT_CHILD", "A"), ("PARENT_CHILD", "A"), ("NO_RELATION", None)]

    result = pair_metrics(gold, preds)

    assert result["direction_n"] == 2
    assert result["direction_accuracy"] == 0.5
    assert result["per_class"]["PARENT_CHILD"]["recall"] == pytest.approx(2 / 3)


def test_floor_always_no_relation_has_zero_f1_on_positive_classes() -> None:
    gold = [_pair("SAME_CONCEPT"), _pair("PARENT_CHILD", "A"), _pair("NO_RELATION"), _pair("NO_RELATION")]

    floor = always_no_relation_floor(gold)

    assert floor["accuracy"] == 0.5
    assert floor["per_class"]["SAME_CONCEPT"]["f1"] == 0.0
    assert floor["per_class"]["NO_RELATION"]["recall"] == 1.0


def test_gold_clusters_chain_same_pairs_into_components() -> None:
    keys = [_key("a"), _key("b"), _key("c"), _key("d")]
    gold = [_pair("SAME_CONCEPT", a="a", b="b"), _pair("SAME_CONCEPT", a="b", b="c"), _pair("NO_RELATION", a="c", b="d")]

    clusters = gold_clusters(keys, gold)

    assert clusters[_key("a")] == clusters[_key("b")] == clusters[_key("c")]
    assert clusters[_key("d")] != clusters[_key("a")]


def test_bcubed_identical_clusterings_score_one() -> None:
    gold = {"a": 0, "b": 0, "c": 1}
    result = bcubed(gold, {"a": 7, "b": 7, "c": 9})
    assert (result["precision"], result["recall"], result["f1"]) == (1.0, 1.0, 1.0)


def test_bcubed_all_singletons_has_full_precision_and_low_recall() -> None:
    gold = {"a": 0, "b": 0, "c": 0}
    result = bcubed(gold, {"a": 1, "b": 2, "c": 3})
    assert result["precision"] == 1.0
    assert result["recall"] == pytest.approx(1 / 3)


def test_bcubed_one_big_cluster_has_full_recall_and_low_precision() -> None:
    gold = {"a": 0, "b": 1, "c": 2}
    result = bcubed(gold, {"a": 0, "b": 0, "c": 0})
    assert result["recall"] == 1.0
    assert result["precision"] == pytest.approx(1 / 3)


def test_edge_metrics_counts_direction() -> None:
    # gold: "narrow" is a child of "broad" (parent is mention B in the pair below)
    gold = [_pair("PARENT_CHILD", "B", a="narrow", b="broad")]
    key_of_concept = {"c1": [_key("narrow")], "c2": [_key("broad")]}

    right = edge_metrics(gold, key_of_concept, {"c1": ["c2"]})
    wrong = edge_metrics(gold, key_of_concept, {"c2": ["c1"]})

    assert (right["recall"], right["precision"]) == (1.0, 1.0)
    assert (wrong["recall"], wrong["precision"]) == (0.0, 0.0)


def test_ocg0_reports_fragmentation_and_cross_paper_concepts() -> None:
    key_of_concept = {"c1": [_key("a"), _key("b")], "c2": [_key("c")]}
    papers = {_key("a"): {"p1"}, _key("b"): {"p2"}, _key("c"): {"p1"}}

    result = ocg0_diagnostic(3, 10, key_of_concept, papers, {"c2": ["c1"]})

    assert result["fragmentation"] == pytest.approx(2 / 3)
    assert result["singleton_concepts"] == 1
    assert result["concepts_in_2plus_papers"] == 1
    assert result["hierarchy_edges"] == 1


def test_judge_pair_maps_flags_to_label_and_parent() -> None:
    agent = ConceptAlignmentAgent(embedder=None)
    answers = {
        (True, True): ("SAME_CONCEPT", None),
        (True, False): ("PARENT_CHILD", "B"),
        (False, True): ("PARENT_CHILD", "A"),
        (False, False): ("NO_RELATION", None),
    }
    for (a_implies_b, b_implies_a), expected in answers.items():
        agent.entailment_judge = MagicMock(
            return_value=SimpleNamespace(
                decision_json=json.dumps({"a_implies_b": a_implies_b, "b_implies_a": b_implies_a, "rationale": "t"})
            )
        )
        assert agent.judge_pair("Method", "a", "def a", "b", "def b") == expected


def test_fewshot_demos_cover_every_label_and_use_the_signature_fields() -> None:
    labels = {(c["a_implies_b"], c["b_implies_a"]) for c in _ENTAILMENT_FEWSHOT_CASES}
    assert labels == {(True, True), (True, False), (False, True), (False, False)}

    demos = _entailment_demos()
    assert len(demos) == len(_ENTAILMENT_FEWSHOT_CASES)
    for demo in demos:
        assert set(demo.inputs().keys()) == {
            "entity_type",
            "mention_a_text",
            "mention_a_definition",
            "mention_b_text",
            "mention_b_definition",
        }
        assert set(json.loads(demo.decision_json)) == {"a_implies_b", "b_implies_a", "rationale"}


# --- SciCo evaluation helpers ---


def _scored_pair(label: str, parent: str | None = None, similarity: float = 0.9, a: str = "x", b: str = "y") -> dict:
    return {
        **_pair(label, parent, a=a, b=b),
        "similarity": similarity,
        "mention_a": {"text": a, "context_claim": f"We use {a} here."},
        "mention_b": {"text": b, "context_claim": f"We use {b} here."},
    }


def test_derive_pair_labels_uses_clusters_and_transitive_ancestors() -> None:
    gold = [
        _scored_pair("SAME_CONCEPT", a="cnn", b="convnet"),
        _scored_pair("PARENT_CHILD", "B", a="cnn", b="neural network"),  # direct parent
        _scored_pair("PARENT_CHILD", "A", a="model", b="cnn"),  # grandparent is A
        _scored_pair("NO_RELATION", a="cnn", b="svm"),
        _scored_pair("NO_RELATION", a="cnn", b="unplaced"),
    ]
    concept_of_key = {
        _key("cnn"): "c1",
        _key("convnet"): "c1",
        _key("neural network"): "c2",
        _key("model"): "c3",
        _key("svm"): "c4",
    }
    concept_parents = {"c1": ["c2"], "c2": ["c3"]}

    labels = derive_pair_labels(gold, concept_of_key, concept_parents)

    assert labels == [
        ("SAME_CONCEPT", None),
        ("PARENT_CHILD", "B"),
        ("PARENT_CHILD", "A"),
        ("NO_RELATION", None),
        ("NO_RELATION", None),  # a mention the pipeline never placed
    ]


def test_predictions_from_scores_treats_unscorable_pairs_as_no_relation() -> None:
    scores = [PairScores(0.1, 0.8, 0.05, 0.05), None]

    assert predictions_from_scores(scores, 0.5, 0.5) == [("SAME_CONCEPT", None), ("NO_RELATION", None)]


def test_tune_thresholds_picks_the_best_macro_f1_and_breaks_ties_low() -> None:
    gold = [_scored_pair("SAME_CONCEPT"), _scored_pair("NO_RELATION"), _scored_pair("NO_RELATION")]
    scores = [
        PairScores(0.1, 0.75, 0.0, 0.0),  # SAME only above 0.7
        PairScores(0.4, 0.55, 0.0, 0.0),  # a weak false positive below 0.6
        PairScores(0.9, 0.05, 0.0, 0.0),
    ]

    same_t, parent_t = tune_thresholds(gold, scores)

    assert 0.6 <= same_t <= 0.7  # separates 0.75 from 0.55; the lowest such grid value wins
    assert parent_t == 0.3  # irrelevant here: ties resolve to the lowest grid value


def test_embedding_only_baseline_never_predicts_a_hierarchy_and_tunes_on_similarity() -> None:
    gold = [
        _scored_pair("SAME_CONCEPT", similarity=0.95),
        _scored_pair("NO_RELATION", similarity=0.8),
        _scored_pair("PARENT_CHILD", "A", similarity=0.9),
    ]

    predictions = embedding_only_predictions(gold, 0.9)

    assert predictions == [("SAME_CONCEPT", None), ("NO_RELATION", None), ("SAME_CONCEPT", None)]
    assert tune_embedding_threshold(gold) in (0.75, 0.8, 0.85, 0.9, 0.95)


def test_bootstrap_macro_f1_is_reproducible_and_reports_a_difference_interval() -> None:
    # macro-F1 averages all three labels, so the gold needs every class for a perfect score to reach 1.0
    gold = [_scored_pair("SAME_CONCEPT")] * 7 + [_scored_pair("PARENT_CHILD", "A")] * 6 + [_scored_pair("NO_RELATION")] * 7
    perfect = [("SAME_CONCEPT", None)] * 7 + [("PARENT_CHILD", "A")] * 6 + [("NO_RELATION", None)] * 7
    floor = [("NO_RELATION", None)] * 20

    first = bootstrap_macro_f1(gold, perfect, floor, n_boot=200, seed=1)

    assert first == bootstrap_macro_f1(gold, perfect, floor, n_boot=200, seed=1)
    assert first["ci95"][0] > 0.9
    assert first["diff_ci95"][0] > 0  # a perfect predictor clearly beats the floor
    assert bootstrap_macro_f1([], [], None) == {"ci95": None, "diff_ci95": None}


class _CountingScorer:
    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def score_pairs(self, pairs):
        self.calls.append(list(pairs))
        return [PairScores(0.0, float(len(a)), 0.0, 0.0) for a, _ in pairs]


def test_caching_scorer_scores_each_distinct_pair_once() -> None:
    inner = _CountingScorer()
    scorer = CachingScorer(inner)

    first = scorer.score_pairs([("aa", "b"), ("c", "d"), ("aa", "b")])
    second = scorer.score_pairs([("c", "d"), ("eee", "f")])

    assert [s.same for s in first] == [2.0, 1.0, 2.0]
    assert [s.same for s in second] == [1.0, 3.0]
    assert inner.calls == [[("aa", "b"), ("c", "d")], [("eee", "f")]]


def test_score_gold_pairs_marks_mentions_in_their_context_and_skips_unlocatable_ones() -> None:
    gold = [_scored_pair("SAME_CONCEPT", a="x1", b="y1"), _scored_pair("NO_RELATION", a="x2", b="y2")]
    gold[1]["mention_b"]["context_claim"] = "A sentence without the mention."
    inner = _CountingScorer()

    scores = score_gold_pairs(inner, gold)

    assert inner.calls == [[("We use <m> x1 </m> here.", "We use <m> y1 </m> here.")]]
    assert scores[0] is not None and scores[1] is None
