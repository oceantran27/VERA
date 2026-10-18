#!/usr/bin/env python3
"""Phase 2d evaluation of P3_ConceptHierarchy (`ConceptAlignmentAgent`).

Three views of the same judge, run manually (not on the request path):
  1. Pair level  -- the two-way entailment judge on hand-labeled pairs (dev and test):
     3-way accuracy, per-class and macro F1, parent-direction accuracy, confusion matrix,
     reported overall and split Method/Task vs Metric, next to an "always NO_RELATION"
     floor.
  2. Cluster level (test runs only) -- B-cubed precision/recall/F1 of the concepts
     `ConceptAlignmentAgent.forward` builds against gold clusters (connected components of
     the human SAME_CONCEPT pairs), plus precision/recall of the hierarchy edges. The
     singleton-definition step is replaced by the stored pool definitions, so the numbers
     do not move with LLM sampling noise in that (unevaluated) step.
  3. OCG-0 diagnostic -- per run: how many mentions/candidate pairs there are, how
     fragmented the concepts are, how many concepts span 2+ papers, how many hierarchy
     edges exist.

Gold files (written by scripts/phase2_import_csv.py): each pair has `pair_id`, `run_id`,
`entity_type`, `mention_a`/`mention_b` {text, definition, ...}, `gold_verdict`
(SAME_CONCEPT | PARENT_CHILD | NO_RELATION) and, for PARENT_CHILD, `parent` ("A" | "B").

Judges: `--judge llm` (entailment judge, the reference) or `--judge scico` (`--scico-model` local path
or repo@revision). For scico, `--tune` picks the same/parent thresholds by pair macro-F1 on dev and
`--sweep` picks linkage + thresholds end to end on dev (pairs labelled from the clustered DAG); the test
split is only scored with the configuration fixed from dev. Reported next to two baselines (always
NO_RELATION, embedding similarity only) with bootstrap 95% intervals.

Note (DEC-ARCH-09): the pair-level `--judge scico` view scores the gold pairs from their single-sentence
`context_claim`, which is NOT the input SciCo was trained on; the cluster-level view (`forward`) now builds the
SciCo-faithful passages from the run's abstracts. SciCo is trusted as published and is not tuned on this gold.

Usage (from backend/):
    python eval_concept_alignment.py --dev app/evaluation/data/concept_alignment_p3_dev.json \
        --test app/evaluation/data/concept_alignment_p3_test.json
    python eval_concept_alignment.py --judge scico --scico-model <path-or-repo@rev> --sweep \
        --dev .../concept_alignment_p3_dev.json --test .../concept_alignment_p3_test.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy  # noqa: F401  # Must precede dspy import to avoid its lazy_import circular dependency

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.llm import dspy_context
from app.models import Claim, Paper
from app.services.pipeline import ConceptAlignmentAgent, _mention_key
from app.services.scico_service import SciCoPairScorer, mark_mention

LABELS = ("SAME_CONCEPT", "PARENT_CHILD", "NO_RELATION")
PHASE2_DIR = Path("app/evaluation/data/phase2")
DEFAULT_OUT = Path("app/evaluation/data/concept_alignment_p3_eval_results.json")


# --- Pair-level metrics ----------------------------------------------------------------


def _f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def pair_metrics(gold: list[dict[str, Any]], predictions: list[tuple[str, Optional[str]]]) -> dict[str, Any]:
    """3-way label metrics + direction accuracy on gold PARENT_CHILD pairs.

    `predictions[i]` is (label, parent) for `gold[i]`. Direction is only scored where the
    gold label is PARENT_CHILD and the prediction is also PARENT_CHILD.
    """
    assert len(gold) == len(predictions)
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for pair, (label, _parent) in zip(gold, predictions):
        confusion[pair["gold_verdict"]][label] += 1

    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        per_class[label] = {**_f1(tp, fp, fn), "support": sum(confusion[label].values())}

    n = len(gold)
    correct = sum(confusion[label][label] for label in LABELS)
    both_parent = [
        (pair, pred)
        for pair, pred in zip(gold, predictions)
        if pair["gold_verdict"] == "PARENT_CHILD" and pred[0] == "PARENT_CHILD"
    ]
    direction_correct = sum(1 for pair, pred in both_parent if pair.get("parent") == pred[1])
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(per_class[label]["f1"] for label in LABELS) / len(LABELS),
        "per_class": per_class,
        "confusion": confusion,
        "direction_accuracy": direction_correct / len(both_parent) if both_parent else None,
        "direction_n": len(both_parent),
    }


def always_no_relation_floor(gold: list[dict[str, Any]]) -> dict[str, Any]:
    return pair_metrics(gold, [("NO_RELATION", None)] * len(gold))


# --- Cluster-level metrics -------------------------------------------------------------


def gold_clusters(keys: list[Any], gold_pairs: list[dict[str, Any]]) -> dict[Any, int]:
    """Connected components of the human SAME_CONCEPT pairs, as key -> cluster id."""
    parent = {key: key for key in keys}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for pair in gold_pairs:
        if pair["gold_verdict"] != "SAME_CONCEPT":
            continue
        key_a = _mention_key(pair["entity_type"], pair["mention_a"]["text"])
        key_b = _mention_key(pair["entity_type"], pair["mention_b"]["text"])
        if key_a in parent and key_b in parent:
            parent[find(key_b)] = find(key_a)

    ids: dict[Any, int] = {}
    return {key: ids.setdefault(find(key), len(ids)) for key in keys}


def bcubed(gold_cluster_of: dict[Any, int], pred_cluster_of: dict[Any, int]) -> dict[str, float]:
    """B-cubed precision/recall/F1 over the keys present in both assignments."""
    keys = [k for k in gold_cluster_of if k in pred_cluster_of]
    if not keys:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}
    gold_members: dict[int, set] = defaultdict(set)
    pred_members: dict[int, set] = defaultdict(set)
    for key in keys:
        gold_members[gold_cluster_of[key]].add(key)
        pred_members[pred_cluster_of[key]].add(key)

    precision = recall = 0.0
    for key in keys:
        gold_set = gold_members[gold_cluster_of[key]]
        pred_set = pred_members[pred_cluster_of[key]]
        overlap = len(gold_set & pred_set)
        precision += overlap / len(pred_set)
        recall += overlap / len(gold_set)
    precision /= len(keys)
    recall /= len(keys)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n": len(keys)}


def edge_metrics(
    gold_pairs: list[dict[str, Any]],
    key_of_concept: dict[str, list[Any]],
    concept_parents: dict[str, list[str]],
) -> dict[str, Any]:
    """Recall over gold PARENT_CHILD pairs; precision over predicted concept edges.

    A predicted edge child_concept -> parent_concept is correct when some gold
    PARENT_CHILD pair links a member of the child to a member of the parent in the right
    direction.
    """
    gold_edges = set()
    for pair in gold_pairs:
        if pair["gold_verdict"] != "PARENT_CHILD" or pair.get("parent") not in ("A", "B"):
            continue
        key_a = _mention_key(pair["entity_type"], pair["mention_a"]["text"])
        key_b = _mention_key(pair["entity_type"], pair["mention_b"]["text"])
        gold_edges.add((key_b, key_a) if pair["parent"] == "A" else (key_a, key_b))  # (child, parent)

    concept_of_key = {key: cid for cid, keys in key_of_concept.items() for key in keys}
    predicted = {(c, p) for c, ps in concept_parents.items() for p in ps}

    recalled = sum(
        1
        for child, parent in gold_edges
        if child in concept_of_key
        and parent in concept_of_key
        and concept_of_key[parent] in concept_parents.get(concept_of_key[child], [])
    )
    correct = sum(
        1
        for child_c, parent_c in predicted
        if any(
            (ck, pk) in gold_edges for ck in key_of_concept.get(child_c, []) for pk in key_of_concept.get(parent_c, [])
        )
    )
    return {
        "gold_edges": len(gold_edges),
        "predicted_edges": len(predicted),
        "recall": recalled / len(gold_edges) if gold_edges else None,
        "precision": correct / len(predicted) if predicted else None,
    }


# --- OCG-0 diagnostic ------------------------------------------------------------------


def ocg0_diagnostic(
    n_mentions: int,
    n_candidate_pairs: int,
    key_of_concept: dict[str, list[Any]],
    papers_of_key: dict[Any, set],
    concept_parents: dict[str, list[str]],
) -> dict[str, Any]:
    """Pair eligibility and fragmentation of one run (our reading of "OCG-0")."""
    n_concepts = len(key_of_concept)
    singletons = sum(1 for keys in key_of_concept.values() if len(keys) == 1)
    cross_paper = sum(
        1 for keys in key_of_concept.values() if len(set().union(*(papers_of_key.get(k, set()) for k in keys))) >= 2
    )
    return {
        "mentions": n_mentions,
        "candidate_pairs": n_candidate_pairs,
        "concepts": n_concepts,
        "fragmentation": n_concepts / n_mentions if n_mentions else None,  # 1.0 = nothing merged
        "singleton_concepts": singletons,
        "singleton_share": singletons / n_concepts if n_concepts else None,
        "concepts_in_2plus_papers": cross_paper,
        "hierarchy_edges": sum(len(ps) for ps in concept_parents.values()),
    }


# --- Baselines, SciCo thresholds, derived labels, bootstrap ----------------------------------

THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SWEEP_GRID = (0.4, 0.5, 0.6, 0.7)  # thresholds for the end-to-end (clustering) sweep on dev
LINKAGES = ("complete", "average")


def embedding_only_predictions(gold: list[dict[str, Any]], threshold: float) -> list[tuple[str, Optional[str]]]:
    """Baseline: SAME_CONCEPT when the definition-embedding similarity clears `threshold`, else
    NO_RELATION. It never predicts a hierarchy: this is what blocking alone would give."""
    return [("SAME_CONCEPT" if pair.get("similarity", 0.0) >= threshold else "NO_RELATION", None) for pair in gold]


def tune_embedding_threshold(gold: list[dict[str, Any]], grid: tuple[float, ...] = (0.75, 0.8, 0.85, 0.9, 0.95)) -> float:
    """Embedding-only threshold with the best macro-F1 on `gold` (ties -> lowest threshold)."""
    return max(grid, key=lambda t: (pair_metrics(gold, embedding_only_predictions(gold, t))["macro_f1"], -t))


def predictions_from_scores(
    scores: list[Any], same_threshold: float, parent_threshold: float
) -> list[tuple[str, Optional[str]]]:
    """Apply the SciCo decision rule; a pair that could not be scored (score None) is NO_RELATION."""
    out: list[tuple[str, Optional[str]]] = []
    for score in scores:
        if score is None:
            out.append(("NO_RELATION", None))
            continue
        label, parent, _ = score.decide(same_threshold, parent_threshold)
        out.append((label, parent))
    return out


def tune_thresholds(
    gold: list[dict[str, Any]], scores: list[Any], grid: tuple[float, ...] = THRESHOLD_GRID
) -> tuple[float, float]:
    """(same_threshold, parent_threshold) with the best pair-level macro-F1 on `gold` (dev only).
    Ties go to the lower thresholds, so the result is deterministic."""
    candidates = [(s, p) for s in grid for p in grid]
    return max(
        candidates,
        key=lambda sp: (pair_metrics(gold, predictions_from_scores(scores, *sp))["macro_f1"], -sp[0], -sp[1]),
    )


def derive_pair_labels(
    gold: list[dict[str, Any]],
    concept_of_key: dict[Any, str],
    concept_parents: dict[str, list[str]],
) -> list[tuple[str, Optional[str]]]:
    """Label every gold pair from the clusters and DAG the pipeline built: same concept ->
    SAME_CONCEPT; one concept an ancestor (transitive) of the other -> PARENT_CHILD with the
    ancestor as parent; otherwise NO_RELATION. Mentions the pipeline did not place -> NO_RELATION."""

    def ancestors(concept: str) -> set[str]:
        seen: set[str] = set()
        stack = list(concept_parents.get(concept, []))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(concept_parents.get(current, []))
        return seen

    out: list[tuple[str, Optional[str]]] = []
    for pair in gold:
        concept_a = concept_of_key.get(_mention_key(pair["entity_type"], pair["mention_a"]["text"]))
        concept_b = concept_of_key.get(_mention_key(pair["entity_type"], pair["mention_b"]["text"]))
        if concept_a is None or concept_b is None:
            out.append(("NO_RELATION", None))
        elif concept_a == concept_b:
            out.append(("SAME_CONCEPT", None))
        elif concept_b in ancestors(concept_a):
            out.append(("PARENT_CHILD", "B"))
        elif concept_a in ancestors(concept_b):
            out.append(("PARENT_CHILD", "A"))
        else:
            out.append(("NO_RELATION", None))
    return out


def bootstrap_macro_f1(
    gold: list[dict[str, Any]],
    predictions: list[tuple[str, Optional[str]]],
    baseline: Optional[list[tuple[str, Optional[str]]]] = None,
    n_boot: int = 1000,
    seed: int = 17,
) -> dict[str, Any]:
    """95% percentile bootstrap (resampling pairs) of the macro-F1, and, when `baseline` is given,
    of the macro-F1 difference predictions - baseline. Small n: read the interval, not the point."""
    rng = random.Random(seed)
    n = len(gold)
    if n == 0:
        return {"ci95": None, "diff_ci95": None}
    stats, diffs = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        g = [gold[i] for i in idx]
        score = pair_metrics(g, [predictions[i] for i in idx])["macro_f1"]
        stats.append(score)
        if baseline is not None:
            diffs.append(score - pair_metrics(g, [baseline[i] for i in idx])["macro_f1"])

    def interval(values: list[float]) -> list[float]:
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]]

    return {"ci95": interval(stats), "diff_ci95": interval(diffs) if diffs else None}


class CachingScorer:
    """Memoizes SciCo scores per (marked_a, marked_b): sweeps re-cluster without re-running the model."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cache: dict[tuple[str, str], Any] = {}

    def score_pairs(self, pairs):
        missing = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if missing:
            for pair, score in zip(missing, self.inner.score_pairs(missing)):
                self.cache[pair] = score
        return [self.cache[p] for p in pairs]


class CachingEmbedder:
    """Memoizes embeddings per text so repeated agent runs do not call the embedding backend again."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cache: dict[str, list[float]] = {}

    @property
    def enabled(self) -> bool:
        return self.inner.enabled

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, await self.inner.embed_texts(missing)))
        return [self.cache[t] for t in texts]


def score_gold_pairs(scorer: Any, gold: list[dict[str, Any]]) -> list[Any]:
    """SciCo scores for gold pairs, from each mention's context sentence; None if a mention cannot
    be located in its context (the pair is then predicted NO_RELATION)."""
    marked = [
        (
            mark_mention(pair["mention_a"]["context_claim"], pair["mention_a"]["text"]),
            mark_mention(pair["mention_b"]["context_claim"], pair["mention_b"]["text"]),
        )
        for pair in gold
    ]
    usable = [i for i, (a, b) in enumerate(marked) if a is not None and b is not None]
    scored = scorer.score_pairs([marked[i] for i in usable]) if usable else []
    out: list[Any] = [None] * len(gold)
    for i, score in zip(usable, scored):
        out[i] = score
    return out


# --- Orchestration ---------------------------------------------------------------------


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_report(gold: list[dict[str, Any]], predictions: list[tuple[str, Optional[str]]]) -> dict[str, Any]:
    result = {"overall": pair_metrics(gold, predictions), "floor_always_no_relation": always_no_relation_floor(gold)}
    for name, types in (("method_task", ("Method", "Task")), ("metric", ("Metric",))):
        subset = [(g, p) for g, p in zip(gold, predictions) if g["entity_type"] in types]
        if subset:
            result[name] = pair_metrics([g for g, _ in subset], [p for _, p in subset])
    return result


def run_pair_level(agent: ConceptAlignmentAgent, gold: list[dict[str, Any]]) -> dict[str, Any]:
    """LLM judge on hand-labeled pairs (from the stored definitions)."""
    predictions = [
        agent.judge_pair(
            pair["entity_type"],
            pair["mention_a"]["text"],
            pair["mention_a"]["definition"],
            pair["mention_b"]["text"],
            pair["mention_b"]["definition"],
        )
        for pair in gold
    ]
    return _split_report(gold, predictions)


class RunStore:
    """Loads a run's pool/claims once and keeps its blocking candidates, so repeated agent runs
    (sweeps, several configurations) only redo the cheap steps."""

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}

    def get(self, run_id: str) -> dict[str, Any]:
        if run_id not in self._runs:
            pool = load_json(PHASE2_DIR / f"pool_{run_id}.json")
            cache = load_json(PHASE2_DIR / "run_cache" / f"{run_id}.json")
            self._runs[run_id] = {
                "pool": pool,
                "papers": [Paper.model_validate(p) for p in cache["papers"]],  # SciCo input is built from abstracts
                "claims": [Claim.model_validate(c) for c in cache["claims"]],
                "definitions": {_mention_key(m["entity_type"], m["text"]): m["definition"] for m in pool["mentions"]},
                "papers_of_key": {_mention_key(m["entity_type"], m["text"]): set(m["paper_ids"]) for m in pool["mentions"]},
                "candidates": None,
            }
        return self._runs[run_id]


async def _run_agent(agent: ConceptAlignmentAgent, store: RunStore, run_id: str):
    """agent.forward on one stored run, with the stored definitions (the singleton step is not
    what this evaluates) and blocking candidates computed once per run."""
    run = store.get(run_id)
    original_define, original_candidates = agent._define_singletons, agent._candidate_pairs
    definitions = run["definitions"]

    async def cached_candidates(keys, defs, threshold=None):
        if run["candidates"] is None:
            run["candidates"] = await original_candidates(keys, defs)
        return run["candidates"]

    agent._define_singletons = lambda keys, contexts: {k: definitions.get(k, contexts[k][0]) for k in keys}
    agent._candidate_pairs = cached_candidates
    try:
        return await agent.forward(papers=run["papers"], claims=run["claims"])
    finally:
        agent._define_singletons, agent._candidate_pairs = original_define, original_candidates


def _assignments(updated_claims: list[Claim], concepts: list[Any]):
    pred_cluster_of: dict[Any, int] = {}
    key_of_concept: dict[str, list[Any]] = defaultdict(list)
    concept_of_key: dict[Any, str] = {}
    concept_ids = {c.concept_id: i for i, c in enumerate(concepts)}
    for claim in updated_claims:
        for mention in claim.entities:
            if mention.concept_id:
                key = _mention_key(mention.entity_type, mention.text)
                if key not in pred_cluster_of:
                    pred_cluster_of[key] = concept_ids[mention.concept_id]
                    key_of_concept[mention.concept_id].append(key)
                    concept_of_key[key] = mention.concept_id
    concept_parents = {c.concept_id: c.parent_concept_ids for c in concepts if c.parent_concept_ids}
    return pred_cluster_of, key_of_concept, concept_of_key, concept_parents


async def run_cluster_level(
    agent: ConceptAlignmentAgent, store: RunStore, gold: list[dict[str, Any]], run_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, Optional[str]]]]:
    """Cluster-level report of one run + (its gold pairs, the labels derived from the DAG)."""
    updated_claims, concepts = await _run_agent(agent, store, run_id)
    run = store.get(run_id)
    pred_cluster_of, key_of_concept, concept_of_key, concept_parents = _assignments(updated_claims, concepts)
    run_gold = [g for g in gold if g["run_id"] == run_id]
    keys = list(pred_cluster_of)
    summary = {
        "run_id": run_id,
        "bcubed": bcubed(gold_clusters(keys, run_gold), pred_cluster_of),
        "edges": edge_metrics(run_gold, key_of_concept, concept_parents),
        "ocg0": ocg0_diagnostic(len(keys), len(run["pool"]["pairs"]), key_of_concept, run["papers_of_key"], concept_parents),
    }
    return summary, run_gold, derive_pair_labels(run_gold, concept_of_key, concept_parents)


async def sweep_dev(make_agent, store: RunStore, dev: list[dict[str, Any]]) -> dict[str, Any]:
    """End-to-end sweep on dev: linkage x (same, parent) thresholds. Each configuration clusters every
    dev run and labels the gold pairs from the resulting DAG; the best pair-level macro-F1 wins
    (ties: complete-link, then lower thresholds). The dev pairs are a sample, so B-cubed is not used."""
    runs = sorted({g["run_id"] for g in dev})
    results = []
    for linkage in LINKAGES:
        for same_t in SWEEP_GRID:
            for parent_t in SWEEP_GRID:
                agent = make_agent(linkage, same_t, parent_t)
                gold_all: list[dict[str, Any]] = []
                derived_all: list[tuple[str, Optional[str]]] = []
                for run_id in runs:
                    updated_claims, concepts = await _run_agent(agent, store, run_id)
                    _, _, concept_of_key, concept_parents = _assignments(updated_claims, concepts)
                    run_gold = [g for g in dev if g["run_id"] == run_id]
                    gold_all += run_gold
                    derived_all += derive_pair_labels(run_gold, concept_of_key, concept_parents)
                metrics = pair_metrics(gold_all, derived_all)
                results.append(
                    {
                        "linkage": linkage,
                        "same_threshold": same_t,
                        "parent_threshold": parent_t,
                        "macro_f1": metrics["macro_f1"],
                        "accuracy": metrics["accuracy"],
                    }
                )
    best = max(
        results, key=lambda r: (r["macro_f1"], r["linkage"] == "complete", -r["same_threshold"], -r["parent_threshold"])
    )
    return {"grid": results, "best": best}


async def main_async(args: argparse.Namespace) -> None:
    settings = get_settings()
    embedder = CachingEmbedder(EmbeddingService(settings))
    scorer = None
    if args.judge == "scico":
        model = args.scico_model or settings.scico_pair_model
        if not model:
            raise SystemExit("--judge scico needs --scico-model or SCICO_PAIR_MODEL")
        scorer = CachingScorer(SciCoPairScorer(model_name_or_path=model))

    def make_agent(linkage: str, same_t: float, parent_t: float) -> ConceptAlignmentAgent:
        return ConceptAlignmentAgent(
            embedder=embedder, pair_scorer=scorer, same_threshold=same_t, parent_threshold=parent_t, linkage=linkage
        )

    config = {"linkage": args.linkage, "same_threshold": args.same_threshold, "parent_threshold": args.parent_threshold}
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge": args.judge,
        "model": settings.llm_model if args.judge == "llm" else (args.scico_model or settings.scico_pair_model),
    }
    dev = load_json(args.dev) if args.dev else None
    test = load_json(args.test) if args.test else None
    store = RunStore()
    embedding_t = tune_embedding_threshold(dev) if dev else 0.85
    report["embedding_only_threshold"] = embedding_t

    with dspy_context(settings):
        if args.judge == "llm":
            agent = make_agent(args.linkage, args.same_threshold, args.parent_threshold)
            if dev:
                report["dev_pairs"] = run_pair_level(agent, dev)
            if test:
                report["test_pairs"] = run_pair_level(agent, test)
        else:
            dev_scores = score_gold_pairs(scorer, dev) if dev else None
            if dev and args.tune:
                config["same_threshold"], config["parent_threshold"] = tune_thresholds(dev, dev_scores)
            if dev and args.sweep:
                report["dev_sweep"] = await sweep_dev(make_agent, store, dev)
                config = {k: report["dev_sweep"]["best"][k] for k in ("linkage", "same_threshold", "parent_threshold")}
            if dev:
                report["dev_pairs"] = _split_report(
                    dev, predictions_from_scores(dev_scores, config["same_threshold"], config["parent_threshold"])
                )
            if test:
                test_scores = score_gold_pairs(scorer, test)
                predictions = predictions_from_scores(test_scores, config["same_threshold"], config["parent_threshold"])
                report["test_pairs"] = _split_report(test, predictions)
                floor = [("NO_RELATION", None)] * len(test)
                embedding = embedding_only_predictions(test, embedding_t)
                report["test_pairs"]["embedding_only"] = pair_metrics(test, embedding)
                report["test_pairs"]["bootstrap_vs_floor"] = bootstrap_macro_f1(test, predictions, floor)
                report["test_pairs"]["bootstrap_vs_embedding_only"] = bootstrap_macro_f1(test, predictions, embedding)
        report["config"] = config
        if dev:
            report["dev_embedding_only"] = pair_metrics(dev, embedding_only_predictions(dev, embedding_t))

        if test:
            agent = make_agent(config["linkage"], config["same_threshold"], config["parent_threshold"])
            runs = sorted({g["run_id"] for g in test if not g.get("augmented")})
            clusters, gold_all, derived_all = [], [], []
            for run_id in runs:
                summary, run_gold, derived = await run_cluster_level(agent, store, test, run_id)
                clusters.append(summary)
                gold_all += run_gold
                derived_all += derived
            report["test_clusters"] = clusters
            if gold_all:
                report["test_end_to_end"] = {
                    "overall": pair_metrics(gold_all, derived_all),
                    "bootstrap_vs_floor": bootstrap_macro_f1(
                        gold_all, derived_all, [("NO_RELATION", None)] * len(gold_all)
                    ),
                }

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("judge:", args.judge, "config:", config)
    for split in ("dev_pairs", "test_pairs"):
        if split in report:
            overall = report[split]["overall"]
            floor = report[split]["floor_always_no_relation"]
            print(
                f"{split}: n={overall['n']} acc={overall['accuracy']:.3f} macroF1={overall['macro_f1']:.3f} "
                f"(floor acc={floor['accuracy']:.3f} macroF1={floor['macro_f1']:.3f})"
            )
    if "test_pairs" in report and "embedding_only" in report["test_pairs"]:
        print("test embedding-only macroF1:", round(report["test_pairs"]["embedding_only"]["macro_f1"], 3))
    for cluster in report.get("test_clusters", []):
        print(cluster["run_id"], "B-cubed", {k: round(v, 3) for k, v in cluster["bcubed"].items() if k != "n"}, cluster["ocg0"])
    print("Wrote", args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", help="dev gold JSON (tuning; pair level)")
    parser.add_argument("--test", help="test gold JSON (pair + cluster level)")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--judge", choices=("llm", "scico"), default="llm")
    parser.add_argument("--scico-model", help="SciCo checkpoint: local path or repo@revision (default SCICO_PAIR_MODEL)")
    parser.add_argument("--linkage", choices=LINKAGES, default="complete")
    parser.add_argument("--same-threshold", type=float, default=0.5)
    parser.add_argument("--parent-threshold", type=float, default=0.5)
    parser.add_argument("--tune", action="store_true", help="scico: pick thresholds by pair-level macro-F1 on dev")
    parser.add_argument(
        "--sweep", action="store_true", help="scico: end-to-end dev sweep over linkage and thresholds (overrides --tune)"
    )
    args = parser.parse_args()
    if not args.dev and not args.test:
        parser.error("give --dev and/or --test")
    if (args.tune or args.sweep) and not args.dev:
        parser.error("--tune/--sweep need --dev")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
