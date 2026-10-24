from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time
from typing import Awaitable, Callable, Literal, Optional

os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tempfile.gettempdir(), "researchpilot-dspy-cache"))

import numpy  # Must be imported before dspy to prevent lazy_import circular dependency
import dspy
from pydantic import BaseModel, Field

from app.config import Settings
from app.embeddings import EmbeddingService
from app.llm import dspy_context, parse_json_payload
from app.models import (
    CanonicalConcept,
    Claim,
    ClaimPair,
    ClaimRelationEnum,
    CitationVerdict,
    ConsistencyReport,
    EntityMention,
    GraphEdge,
    OpenGapCandidate,
    Outline,
    Paper,
    RelatedWorkDraft,
    ReportReference,
    ResearchReport,
    RhetoricalType,
    SearchResults,
    StatusEvent,
    SynthesisOutput,
)
from app.services.citation_verification import CitationVerificationAgent
from app.services.claim_classifier import ClaimClassifier
from app.services.extraction_adapters import build_claims_with_entities
from app.services.graph_consistency import check_consistency
from app.services.hierarchy_resolution import (
    agglomerative_clusters,
    build_concept_dag,
    complete_link_clusters,
    entailment_verdict,
    filter_valid_open_gaps,
)
from app.services.outline import OutlineBuilder, build_outline
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.scibert_service import SciBERTService
from app.services.scico_service import SciCoPairScorer, build_context_window
from app.services.scierc_service import SciERCService
from app.services.search import SearchAgent
from app.utils.sentence_splitter import split_abstract_into_sentences
from app.vector_store import QdrantArtifactStore

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]


class SynthesisSchema(SynthesisOutput):
    pass


class RelatedWorkSchema(RelatedWorkDraft):
    pass


class ExtractionAgent(dspy.Module):
    """3-step, per-paper structured extraction: exact sentence segmentation,
    SciBERT csabstruct rhetorical classification, SciERC named entity recognition,
    and deterministic containment attachment. Replaces fragile LLM claim segmentation
    and entity hallucination with 100% exact data provenance.
    """

    def __init__(
        self,
        scibert_service: Optional[SciBERTService] = None,
        scierc_service: Optional[SciERCService] = None,
    ) -> None:
        super().__init__()
        self.scibert_service = (
            scibert_service
            if scibert_service is not None
            else SciBERTService.get_instance()
        )
        self.scierc_service = (
            scierc_service
            if scierc_service is not None
            else SciERCService.get_instance()
        )

    def forward(self, question: str, paper: Paper) -> list[Claim]:
        abstract = paper.abstract or ""
        if not abstract.strip():
            return []

        # 1. Split abstract into exact sentence spans
        sentences = split_abstract_into_sentences(abstract)
        if not sentences:
            return []

        # 2. Extract scientific entities via SciERC tagger, one sentence at a time with neighbouring
        #    sentences as context (the input shape SciERC taggers are trained and evaluated on)
        entities = self.scierc_service.extract_entities_in_sentences(abstract, sentences)

        # 3. Predict rhetorical roles for each sentence via SciBERT csabstruct
        sentence_texts = [s.text for s in sentences]
        sentence_roles = self.scibert_service.predict_roles(sentence_texts)

        # 4. Attach entities to claims via mathematical containment
        return build_claims_with_entities(
            paper_id=paper.id,
            sentences=sentences,
            sentence_roles=sentence_roles,
            entities=entities,
        )


# --- Cross-Document Concept Alignment ---
# Definition-Augmented Relational Reasoning for scientific concepts.

# Blocking threshold on definition-embedding cosine. 0.75 produced 150-2600 candidate pairs per
# benchmark question (Phase 2a); raised to 0.85 (user decision) with a 0.75-0.85 audit sample to
# report what the cut drops.
_CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD = 0.85
# Mentions defined per LLM call in Step 2 (single calls of 110+ mentions omitted trailing IDs).
_SINGLETON_BATCH_SIZE = 50
# P3 compares only these entity types (Phase 2 scope: SciCo validated Method/Task, Metric is
# needed by P7). Other SciERC types keep concept_id=None.
_P3_ENTITY_TYPES: tuple[str, ...] = ("Task", "Method", "Metric")

_MentionKey = tuple[str, str]  # (entity_type, normalized text)


def _mention_key(entity_type: str, text: str) -> _MentionKey:
    return (entity_type, text.strip().lower())


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class BatchSingletonDefinitionSignature(dspy.Signature):
    """Write short, self-contained, contextualized definitions for a list of scientific
    entity mentions, based on how each is used in its context claim.
    You must provide a definition for EVERY item in the input list without skipping any ID.
    Return JSON only in the format:
    {"definitions": [{"id": int, "definition": str}, ...]}
    """

    entities_json = dspy.InputField(
        desc='JSON list of items: [{"id": int, "entity_text": str, "entity_type": str, "context_claim": str}]'
    )
    definitions_json = dspy.OutputField(
        desc='JSON object: {"definitions": [{"id": int, "definition": str}]}'
    )


class BatchSingletonItem(BaseModel):
    id: int
    definition: str


class BatchSingletonSchema(BaseModel):
    definitions: list[BatchSingletonItem] = Field(default_factory=list)


# Experimental variant of `BatchSingletonDefinitionSignature`, under evaluation per
# `.claude/plans/concept_alignment_neighbor_context_plan.md` -- NOT used by
# `ConceptAlignmentAgent.forward()`, only by the standalone evaluation script
# `backend/scripts/_regenerate_gold_definitions_with_context.py`. Do not wire this
# into production until that plan's Phase 4 explicitly approves it. (This engineering
# note is a Python comment, not part of the docstring/prompt -- see the LLM-facing
# review at `.claude/reviews/archive/concept_alignment_relational_step_review.md` §8 for why
# that distinction matters here.)
class ContextEnrichedSingletonDefinitionSignature(dspy.Signature):
    """Write short, self-contained, contextualized definitions for a list of scientific
    entity mentions, based on how each is used in its context claim. Each item may
    also include context_before and/or context_after -- the sentences immediately
    preceding/following the context_claim in the same abstract (empty string when
    unavailable). The mention itself is always in context_claim, never in
    context_before/context_after; use those only as supporting context to disambiguate
    what the mention refers to (e.g. whether it names a trained model artifact vs. the
    training process that produces it).
    You must provide a definition for EVERY item in the input list without skipping any ID.
    Return JSON only in the format:
    {"definitions": [{"id": int, "definition": str}, ...]}
    """

    entities_json = dspy.InputField(
        desc='JSON list of items: [{"id": int, "entity_text": str, "entity_type": str, '
        '"context_claim": str, "context_before": str, "context_after": str}]'
    )
    definitions_json = dspy.OutputField(
        desc='JSON object: {"definitions": [{"id": int, "definition": str}]}'
    )


# Experimental variant of `BatchSingletonDefinitionSignature`, under evaluation per
# the Step-2-prompt-quality review in `.claude/reviews/archive/
# concept_alignment_relational_step_review.md` (Section 10) -- NOT used by
# `ConceptAlignmentAgent.forward()`, only by the standalone evaluation script
# `backend/scripts/_regenerate_gold_definitions_improved_prompt.py`. Uses the SAME
# context_claim as production (no neighbor claims -- that variable was already
# tested and rejected separately); only the prompt/instructions and few-shot
# exemplars differ from the production signature.
class ImprovedSingletonDefinitionSignature(dspy.Signature):
    """Write a definition for each scientific entity mention, based on how it is used in
    its context claim. These definitions will later be compared PAIRWISE by another
    judge to decide whether two mentions denote the same underlying concept, whether
    one is a broader/narrower version of the other, or whether they are unrelated --
    so every definition MUST make the following two things explicit, whenever they can
    be determined from the context claim:
    1. Whether the mention names a GENERAL family/category of things, or a SPECIFIC
       named instance/variant/subtype of a broader category (and if specific, name the
       broader category when it is inferable from context).
    2. Whether the mention refers to a PROCESS/technique/procedure/method being
       performed, or an ARTIFACT/output/result produced by such a process (e.g. a
       trained model, a saved checkpoint, a dataset, a generated report) -- these are
       different kinds of things even when tightly related in practice.
    Use entity_type (Task/Method/Metric/Material/OtherScientificTerm/Generic) to decide what a definition
    should emphasize: a Method definition should say what technique it is and how it
    works or what it is applied to; a Metric definition should say what it measures and
    how; a Task definition should describe the objective being solved; a Material
    definition should describe what data, resource or benchmark it contains and its purpose.
    Keep each definition to 1-2 sentences (roughly 20-45 words) -- long enough to be
    unambiguous about points 1-2 above, but not a full paragraph.
    You must provide a definition for EVERY item in the input list without skipping any ID.
    Return JSON only in the format:
    {"definitions": [{"id": int, "definition": str}, ...]}
    """

    entities_json = dspy.InputField(
        desc='JSON list of items: [{"id": int, "entity_text": str, "entity_type": str, "context_claim": str}]'
    )
    definitions_json = dspy.OutputField(
        desc='JSON object: {"definitions": [{"id": int, "definition": str}]}'
    )


# Fixed Few-Shot exemplars for `ImprovedSingletonDefinitionSignature`. Entirely
# synthetic, same non-leak discipline as the Step 4 exemplars above -- distinct texts
# from those too, so no overlap with either the gold set or the Step 4 demos.
_IMPROVED_SINGLETON_FEWSHOT_CASES: list[dict[str, str]] = [
    {
        "entity_text": "data augmentation",
        "entity_type": "Method",
        "context_claim": "We apply data augmentation to increase the diversity of our limited training set.",
        "definition": "Data augmentation is a general family of techniques (a process, not an artifact) that artificially expands a training dataset by applying transformations to existing examples.",
    },
    {
        "entity_text": "random crop augmentation",
        "entity_type": "Method",
        "context_claim": "During training, we use random crop augmentation to extract sub-regions from each image.",
        "definition": "Random crop augmentation is a specific data augmentation technique (a process) that extracts random sub-regions from training images -- one particular instance of the broader data augmentation category, not a general family itself.",
    },
    {
        "entity_text": "fine-tuned checkpoint",
        "entity_type": "Method",
        "context_claim": "We release the fine-tuned checkpoint for public use.",
        "definition": "A fine-tuned checkpoint is a saved model artifact (an output, not a process) -- the trained parameters produced after fine-tuning a pretrained model on a downstream task.",
    },
    {
        "entity_text": "clean accuracy",
        "entity_type": "Metric",
        "context_claim": "We report clean accuracy alongside robustness metrics.",
        "definition": "Clean accuracy is a specific metric that measures classification accuracy on unperturbed, in-distribution test data, distinct from broader perturbation-based evaluation methodologies.",
    },
]


def _improved_singleton_definition_demos() -> list[dspy.Example]:
    items = [
        {
            "id": i,
            "entity_text": case["entity_text"],
            "entity_type": case["entity_type"],
            "context_claim": case["context_claim"],
        }
        for i, case in enumerate(_IMPROVED_SINGLETON_FEWSHOT_CASES)
    ]
    definitions = [
        {"id": i, "definition": case["definition"]} for i, case in enumerate(_IMPROVED_SINGLETON_FEWSHOT_CASES)
    ]
    return [
        dspy.Example(
            entities_json=json.dumps(items, ensure_ascii=False),
            definitions_json=json.dumps({"definitions": definitions}, ensure_ascii=False),
        ).with_inputs("entities_json")
    ]


class EntailmentJudgmentSignature(dspy.Signature):
    """Judge whether two scientific concept mentions of the same entity type (Task,
    Method or Metric), possibly from different papers and worded differently, are linked
    by entailment. Answer two independent yes/no questions:
    - a_implies_b: is EVERY instance of concept A necessarily also an instance of
      concept B (A is the same as, or narrower than, B)?
    - b_implies_a: the reverse.
    Both true: same concept in different wording (singular/plural, acronym vs full name,
    'X model' vs 'X embedding' when interchangeable in nearly all contexts).
    Exactly one true: the concept being implied-to is the broader parent, the other is a
    narrower child (a variant tied to a specific dataset, setup, domain or checkpoint).
    Neither true: no relation, which includes sibling concepts at the same level of
    specificity (two different normalization methods), a task vs a method or data
    representation used for it, an artifact vs the process that produces it, and two
    different metrics. Faceted-query test (Mysore et al. 2021, used by SciCo): if
    searching for one mention would be acceptable when it returns the other in nearly
    all contexts, both directions hold; if searching for the broad concept would be
    flooded by the narrow variants, the variants are its children. Sharing a topic is
    NOT enough. Judge from the definitions only, not from input order or popularity.
    Return JSON only.
    """

    entity_type = dspy.InputField()
    mention_a_text = dspy.InputField()
    mention_a_definition = dspy.InputField()
    mention_b_text = dspy.InputField()
    mention_b_definition = dspy.InputField()
    decision_json = dspy.OutputField(
        desc='JSON object: {"a_implies_b": true|false, "b_implies_a": true|false, "rationale": str}'
    )


class EntailmentDecisionSchema(BaseModel):
    a_implies_b: bool
    b_implies_a: bool
    rationale: str


# Fixed Few-Shot exemplars for the two-way entailment judge (DEC-MODEL-05). Hand-crafted
# and synthetic -- NOT derived from any real pipeline run or paper -- so they cannot leak
# into the Phase 2 goldset. The first seven are the previously validated relational
# exemplars re-expressed as two entailment flags (they target reversed-direction errors,
# artifact-vs-process confusion and "same topic" over-subsumption); the last three are
# the cases the SciCo paper itself calls out (naming variants vs hierarchy).
_ENTAILMENT_FEWSHOT_CASES: list[dict] = [
    {
        "entity_type": "Method",
        "mention_a_text": "sparse attention",
        "mention_a_definition": "Sparse attention is an attention mechanism that reduces computation by restricting attention to a subset of tokens.",
        "mention_b_text": "attention sparsification",
        "mention_b_definition": "Attention sparsification refers to techniques that limit the attention mechanism to computing scores for only a subset of token pairs.",
        "a_implies_b": True,
        "b_implies_a": True,
        "rationale": "Both describe the same technique of restricting attention computation to a subset of tokens; they differ only in naming, not in meaning.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "data augmentation",
        "mention_a_definition": "Data augmentation is a general family of techniques that artificially expand a training dataset by applying transformations to existing examples.",
        "mention_b_text": "random crop augmentation",
        "mention_b_definition": "Random crop augmentation is a specific image data augmentation technique that extracts random sub-regions from training images.",
        "a_implies_b": False,
        "b_implies_a": True,
        "rationale": "Every random crop augmentation is a data augmentation, but not the reverse, so B implies A: A is the broader parent and B its child.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "beam search decoding",
        "mention_a_definition": "Beam search decoding is a specific decoding strategy that keeps the top-k highest scoring partial sequences at each generation step.",
        "mention_b_text": "decoding strategy",
        "mention_b_definition": "Decoding strategy refers to the general family of algorithms used to generate output sequences from a trained sequence model, such as greedy search, beam search, or sampling.",
        "a_implies_b": True,
        "b_implies_a": False,
        "rationale": "Beam search is one decoding strategy, so A implies B; B is the broader parent. The broad concept can appear as either mention, so judge by the definitions, not by order.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "fine-tuned checkpoint",
        "mention_a_definition": "A fine-tuned checkpoint is a saved model artifact produced after fine-tuning a pretrained model on a downstream task.",
        "mention_b_text": "fine-tuning procedure",
        "mention_b_definition": "The fine-tuning procedure is the training process of further updating a pretrained model's parameters on task-specific labeled data.",
        "a_implies_b": False,
        "b_implies_a": False,
        "rationale": "An artifact (a saved output) and the process that produces it are different kinds of entities; neither implies the other even though they are closely related in practice.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "layer normalization",
        "mention_a_definition": "Layer normalization is a technique that normalizes activations across the feature dimension within each training example.",
        "mention_b_text": "batch normalization",
        "mention_b_definition": "Batch normalization is a technique that normalizes activations across the batch dimension using statistics computed over a mini-batch.",
        "a_implies_b": False,
        "b_implies_a": False,
        "rationale": "Distinct sibling methods at the same level of specificity; neither is a kind of the other despite the topical similarity.",
    },
    {
        "entity_type": "Task",
        "mention_a_text": "document classification",
        "mention_a_definition": "Document classification is the task of assigning a predefined category label to an entire text document.",
        "mention_b_text": "document embedding representation",
        "mention_b_definition": "A document embedding representation is a fixed-length vector encoding of a document's content, used as input features for various downstream tasks such as retrieval or clustering.",
        "a_implies_b": False,
        "b_implies_a": False,
        "rationale": "A task and a data representation are different kinds of entities. Sharing the topic 'documents' does not make one a subtype of the other.",
    },
    {
        "entity_type": "Metric",
        "mention_a_text": "clean accuracy",
        "mention_a_definition": "Clean accuracy is a specific metric measuring a model's classification accuracy on unperturbed, in-distribution test data.",
        "mention_b_text": "robust accuracy",
        "mention_b_definition": "Robust accuracy is a metric measuring a model's classification accuracy on adversarially perturbed or distribution-shifted inputs.",
        "a_implies_b": False,
        "b_implies_a": False,
        "rationale": "Two different metrics computed on different data conditions; both are accuracy variants but neither is an instance of the other.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "artificial neural networks",
        "mention_a_definition": "Artificial neural networks are computational models built from layers of interconnected units whose weights are learned from data.",
        "mention_b_text": "neural networks",
        "mention_b_definition": "Neural networks are learning models composed of layers of interconnected units whose weights are trained on data.",
        "a_implies_b": True,
        "b_implies_a": True,
        "rationale": "Only a different way of naming the same concept. 'Artificial' looks more specific on the surface but adds no real restriction, so this is not a hierarchy.",
    },
    {
        "entity_type": "Task",
        "mention_a_text": "POS tagging",
        "mention_a_definition": "POS tagging is the task of assigning a part-of-speech label to each word in a sentence.",
        "mention_b_text": "PTB POS tagging",
        "mention_b_definition": "PTB POS tagging is part-of-speech tagging evaluated on the Penn Treebank with its specific tag set.",
        "a_implies_b": False,
        "b_implies_a": True,
        "rationale": "Tying the task to one dataset and tag set adds a concrete restriction, so B is a child of A. Searching for POS tagging would be flooded by dataset-specific variants.",
    },
    {
        "entity_type": "Method",
        "mention_a_text": "ELMo model",
        "mention_a_definition": "The ELMo model is a pretrained deep contextual language representation produced by a bidirectional language model.",
        "mention_b_text": "ELMo embedding",
        "mention_b_definition": "An ELMo embedding is the contextual word representation produced by the ELMo pretrained bidirectional language model.",
        "a_implies_b": True,
        "b_implies_a": True,
        "rationale": "The two phrasings are interchangeable in nearly all contexts, so they name the same concept.",
    },
]


def _entailment_demos() -> list[dspy.Example]:
    return [
        dspy.Example(
            entity_type=case["entity_type"],
            mention_a_text=case["mention_a_text"],
            mention_a_definition=case["mention_a_definition"],
            mention_b_text=case["mention_b_text"],
            mention_b_definition=case["mention_b_definition"],
            decision_json=json.dumps(
                {
                    "a_implies_b": case["a_implies_b"],
                    "b_implies_a": case["b_implies_a"],
                    "rationale": case["rationale"],
                }
            ),
        ).with_inputs(
            "entity_type", "mention_a_text", "mention_a_definition", "mention_b_text", "mention_b_definition"
        )
        for case in _ENTAILMENT_FEWSHOT_CASES
    ]


class ConceptAlignmentAgent(dspy.Module):
    """Cross-document concept alignment: singleton definition -> cheap embedding-similarity
    filter (blocking) -> pair judgment for survivors only -> clustering and DAG.

    The pair judge is the SciCo checkpoint (`pair_scorer`, DEC-ARCH-04/09: both input orders,
    probabilities, agglomerative clustering) when configured, otherwise the LLM two-way
    entailment judge with complete-link clustering. SciCo gets its trained input: the abstract
    sentences x-1, x, x+1 around each mention with an exact `<m> ... </m>` marker (`build_context_window`).

    Candidate pairs are restricted to matching `entity_type` (a Method is never
    compared against a Dataset). Exact-string matches (case-insensitive) are merged
    immediately via their normalized text, without any LLM/embedding call — only
    distinct-string mentions of the same type go through the filter+relational steps.
    Runs once, after all papers' Claims have been gathered (not per-paper).
    """

    def __init__(
        self,
        embedder: Optional[EmbeddingService] = None,
        pair_scorer: Optional[SciCoPairScorer] = None,
        same_threshold: float = 0.6,
        parent_threshold: float = 0.4,
        linkage: Literal["complete", "average"] = "average",
    ) -> None:
        super().__init__()
        self.embedder = embedder
        # SciCo pair scorer (DEC-ARCH-04); None keeps the LLM entailment judge below.
        self.pair_scorer = pair_scorer
        self.same_threshold = same_threshold
        self.parent_threshold = parent_threshold
        self.linkage = linkage
        self.singleton_definer = dspy.Predict(BatchSingletonDefinitionSignature)
        self.entailment_judge = dspy.Predict(EntailmentJudgmentSignature)
        self.entailment_judge.demos = _entailment_demos()

    def judge_pair(
        self, entity_type: str, a_text: str, a_definition: str, b_text: str, b_definition: str
    ) -> tuple[str, Optional[str]]:
        """Two-way entailment judgment for one mention pair -> (label, parent).

        label is SAME_CONCEPT, PARENT_CHILD (parent is "A" or "B") or NO_RELATION. One
        retry on a malformed answer, then NO_RELATION: a pair that could not be judged is
        never merged.
        """
        last_error: Optional[Exception] = None
        for _attempt in range(2):
            try:
                prediction = self.entailment_judge(
                    entity_type=entity_type,
                    mention_a_text=a_text,
                    mention_a_definition=a_definition,
                    mention_b_text=b_text,
                    mention_b_definition=b_definition,
                )
                parsed = parse_json_payload(prediction.decision_json, EntailmentDecisionSchema)
                return entailment_verdict(parsed.a_implies_b, parsed.b_implies_a)
            except Exception as exc:
                last_error = exc
        logger.warning("Entailment judgment failed for (%r, %r): %s", a_text, b_text, last_error)
        return "NO_RELATION", None

    @staticmethod
    def _group_mentions(
        claims: list[Claim], entity_types: Optional[tuple[str, ...]] = None
    ) -> tuple[dict[_MentionKey, list[tuple[int, int]]], dict[_MentionKey, tuple[str, str]]]:
        """Step 1: collapse identical (entity_type, normalized text) mentions into one group.

        Returns (groups, contexts): `groups[key]` lists (claim_index, entity_index)
        occurrences; `contexts[key]` is (mention text, context claim text) of the first one.
        `entity_types`, when given, drops every mention of another type.
        """
        groups: dict[_MentionKey, list[tuple[int, int]]] = {}
        contexts: dict[_MentionKey, tuple[str, str]] = {}
        for claim_index, claim in enumerate(claims):
            for entity_index, mention in enumerate(claim.entities):
                if entity_types is not None and mention.entity_type not in entity_types:
                    continue
                key = _mention_key(mention.entity_type, mention.text)
                groups.setdefault(key, []).append((claim_index, entity_index))
                contexts.setdefault(key, (mention.text, claim.text))
        return groups, contexts

    def _define_singletons(
        self, keys: list[_MentionKey], contexts: dict[_MentionKey, tuple[str, str]]
    ) -> dict[_MentionKey, str]:
        """Step 2: batched LLM calls defining every unique mention (1 retry per batch, then raises).

        Mentions go out in batches of `_SINGLETON_BATCH_SIZE`: a single call for 110+
        mentions was observed to omit trailing IDs (Phase 2a: 2 of 45 benchmark questions).
        """
        definitions: dict[_MentionKey, str] = {}
        for start in range(0, len(keys), _SINGLETON_BATCH_SIZE):
            batch_keys = keys[start : start + _SINGLETON_BATCH_SIZE]
            items = [
                {
                    "id": i,
                    "entity_text": contexts[key][0],
                    "entity_type": key[0],
                    "context_claim": contexts[key][1],
                }
                for i, key in enumerate(batch_keys)
            ]
            items_json = json.dumps(items, ensure_ascii=False)

            def_map: dict[int, str] = {}
            last_error: Optional[Exception] = None

            for attempt in range(1, 3):
                try:
                    prediction = self.singleton_definer(entities_json=items_json)
                    parsed = parse_json_payload(prediction.definitions_json, BatchSingletonSchema)
                    candidate_map = {
                        item.id: item.definition.strip()
                        for item in parsed.definitions
                        if item.definition and item.definition.strip()
                    }
                    missing_ids = [i for i in range(len(batch_keys)) if i not in candidate_map]
                    if missing_ids:
                        raise ValueError(f"LLM omitted definitions for entity IDs: {missing_ids}")
                    def_map = candidate_map
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == 2:
                        raise RuntimeError(
                            f"Batch Singleton Definition failed after 2 attempts for {len(batch_keys)} entities: {last_error}"
                        ) from last_error

            for i, key in enumerate(batch_keys):
                definitions[key] = def_map[i]
        return definitions

    async def _candidate_pairs(
        self,
        keys: list[_MentionKey],
        definitions: dict[_MentionKey, str],
        threshold: float = _CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD,
    ) -> list[tuple[_MentionKey, _MentionKey, float]]:
        """Step 3: same-entity_type pairs whose definition embeddings clear the cosine
        threshold. Without an embedder every same-type pair survives (similarity 0.0)."""
        vector_by_key: dict[_MentionKey, list[float]] = {}
        if self.embedder is not None and self.embedder.enabled and len(keys) > 1:
            vectors = await self.embedder.embed_texts([definitions[key] for key in keys])
            vector_by_key = dict(zip(keys, vectors))

        candidate_pairs: list[tuple[_MentionKey, _MentionKey, float]] = []
        for i, key_a in enumerate(keys):
            for key_b in keys[i + 1 :]:
                if key_a[0] != key_b[0]:
                    continue
                if key_a in vector_by_key and key_b in vector_by_key:
                    similarity = _cosine_similarity(vector_by_key[key_a], vector_by_key[key_b])
                    if similarity >= threshold:
                        candidate_pairs.append((key_a, key_b, similarity))
                else:
                    # No embedder configured (e.g. disabled) — fall back to comparing
                    # every same-type pair directly via the expensive step.
                    candidate_pairs.append((key_a, key_b, 0.0))
        return candidate_pairs

    def _cluster_with_llm(
        self,
        keys: list[_MentionKey],
        contexts: dict[_MentionKey, tuple[str, str]],
        definitions: dict[_MentionKey, str],
        candidates: list[tuple[_MentionKey, _MentionKey, float]],
    ) -> tuple[list[list[_MentionKey]], list[tuple[_MentionKey, _MentionKey, float]]]:
        """Step 4-5 (LLM judge): two-way entailment per candidate, then complete-link clusters
        (merge only when every cross pair was judged SAME). Edges are scored by block similarity."""
        same_pairs: dict[frozenset, float] = {}
        child_parent_edges: list[tuple[_MentionKey, _MentionKey, float]] = []
        for key_a, key_b, similarity in candidates:
            label, parent = self.judge_pair(
                key_a[0],
                contexts[key_a][0],
                definitions[key_a],
                contexts[key_b][0],
                definitions[key_b],
            )
            if label == "SAME_CONCEPT":
                same_pairs[frozenset((key_a, key_b))] = similarity
            elif label == "PARENT_CHILD":
                child, parent_key = (key_b, key_a) if parent == "A" else (key_a, key_b)
                child_parent_edges.append((child, parent_key, similarity))
        return complete_link_clusters(keys, same_pairs), child_parent_edges

    @staticmethod
    def _occurrence_passage(
        claims: list[Claim],
        abstracts: dict[str, str],
        occurrence: tuple[int, int],
        cache: dict[tuple[int, int], Optional[str]],
    ) -> Optional[str]:
        """SciCo passage (sentences x-1, x, x+1, exact marker) of one (claim_index, entity_index)
        occurrence; None when the paper's abstract is missing, the span no longer matches the
        mention text in it (P1 Invariant), or the mention does not lie inside a single sentence."""
        if occurrence not in cache:
            claim_index, entity_index = occurrence
            claim = claims[claim_index]
            mention = claim.entities[entity_index]
            abstract = abstracts.get(claim.paper_id)
            start, end = mention.span
            valid = abstract is not None and abstract[start:end] == mention.text
            cache[occurrence] = build_context_window(abstract, mention.span) if valid else None
        return cache[occurrence]

    @classmethod
    def _passage_pair(
        cls,
        key_a: _MentionKey,
        key_b: _MentionKey,
        groups: dict[_MentionKey, list[tuple[int, int]]],
        claims: list[Claim],
        abstracts: dict[str, str],
        cache: dict[tuple[int, int], Optional[str]],
    ) -> Optional[tuple[str, str]]:
        """Passages for a candidate pair: SciCo was trained on cross-document pairs, so prefer one
        occurrence of each mention from two different papers; otherwise the first usable occurrences."""
        usable_a = [
            (o, p) for o in groups[key_a] if (p := cls._occurrence_passage(claims, abstracts, o, cache)) is not None
        ]
        usable_b = [
            (o, p) for o in groups[key_b] if (p := cls._occurrence_passage(claims, abstracts, o, cache)) is not None
        ]
        if not usable_a or not usable_b:
            return None
        for occ_a, passage_a in usable_a:
            for occ_b, passage_b in usable_b:
                if claims[occ_a[0]].paper_id != claims[occ_b[0]].paper_id:
                    return passage_a, passage_b
        return usable_a[0][1], usable_b[0][1]

    async def _cluster_with_scorer(
        self,
        keys: list[_MentionKey],
        groups: dict[_MentionKey, list[tuple[int, int]]],
        claims: list[Claim],
        abstracts: dict[str, str],
        candidates: list[tuple[_MentionKey, _MentionKey, float]],
    ) -> tuple[list[list[_MentionKey]], list[tuple[_MentionKey, _MentionKey, float]]]:
        """Step 4-5 (SciCo): score each candidate in both orders from SciCo-style passages, decide
        SAME / PARENT_CHILD / NO_RELATION by threshold, then agglomerate. Edges and cluster links
        carry the SciCo probabilities. Pairs with no usable passage are skipped (treated as unrelated)."""
        scored: list[tuple[_MentionKey, _MentionKey]] = []
        inputs: list[tuple[str, str]] = []
        cache: dict[tuple[int, int], Optional[str]] = {}
        for key_a, key_b, _similarity in candidates:
            passages = self._passage_pair(key_a, key_b, groups, claims, abstracts, cache)
            if passages is None:
                continue
            scored.append((key_a, key_b))
            inputs.append(passages)
        if len(scored) < len(candidates):
            logger.warning("SciCo scoring skipped %d candidate pairs with no usable passage.", len(candidates) - len(scored))

        scores = await asyncio.to_thread(self.pair_scorer.score_pairs, inputs) if inputs else []
        same_scores: dict[frozenset, float] = {}
        child_parent_edges: list[tuple[_MentionKey, _MentionKey, float]] = []
        for (key_a, key_b), pair_scores in zip(scored, scores):
            label, parent, score = pair_scores.decide(self.same_threshold, self.parent_threshold)
            if label == "SAME_CONCEPT":
                same_scores[frozenset((key_a, key_b))] = score
            elif label == "PARENT_CHILD":
                child, parent_key = (key_b, key_a) if parent == "A" else (key_a, key_b)
                child_parent_edges.append((child, parent_key, score))
        clusters = agglomerative_clusters(keys, same_scores, self.same_threshold, self.linkage)
        return clusters, child_parent_edges

    async def forward(
        self, papers: list[Paper], claims: list[Claim]
    ) -> tuple[list[Claim], list[CanonicalConcept]]:
        # 1. Group every mention occurrence by (entity_type, normalized text). This is
        # the exact-string dedup: identical mentions collapse into one group up front.
        # Only Task/Method/Metric go through P3 (Phase 2 scope decision).
        groups, contexts = self._group_mentions(claims, _P3_ENTITY_TYPES)
        keys = list(groups.keys())

        # 2. Batched Singleton definitions: 1 single LLM call for all K unique groups.
        definitions = self._define_singletons(keys, contexts)

        # 3. Cheap embedding-similarity filter (blocking), restricted to matching entity_type.
        candidates = await self._candidate_pairs(keys, definitions)

        # 4-5. Judge the survivors of step 3 and cluster them: SciCo pair scorer when configured
        # (DEC-ARCH-04), otherwise the LLM two-way entailment judge with complete-link clusters.
        if self.pair_scorer is not None:
            abstracts = {paper.id: paper.abstract for paper in papers}
            clusters, child_parent_edges = await self._cluster_with_scorer(keys, groups, claims, abstracts, candidates)
        else:
            clusters, child_parent_edges = self._cluster_with_llm(keys, contexts, definitions, candidates)

        concept_id_by_key: dict[_MentionKey, str] = {}
        concepts: list[CanonicalConcept] = []
        for member_keys in clusters:
            member_mentions = [
                claims[claim_index].entities[entity_index]
                for key in member_keys
                for claim_index, entity_index in groups[key]
            ]
            concept = CanonicalConcept(member_mentions=member_mentions, definition=definitions[member_keys[0]])
            concepts.append(concept)
            for key in member_keys:
                concept_id_by_key[key] = concept.concept_id

        # 5b. Lift key-level edges to concept level and build the DAG (multi-parent, cycles
        # broken by dropping the weakest edge with a warning).
        concept_edges = [
            (concept_id_by_key[child], concept_id_by_key[parent_key], score)
            for child, parent_key, score in child_parent_edges
        ]
        parents_by_concept_id, dag_warnings = build_concept_dag(concept_edges)
        for warning in dag_warnings:
            logger.warning(warning)
        if parents_by_concept_id:
            concepts = [
                concept.model_copy(update={"parent_concept_ids": parents_by_concept_id[concept.concept_id]})
                if concept.concept_id in parents_by_concept_id
                else concept
                for concept in concepts
            ]

        # 6. Write concept_id back onto each Claim's entities (in-place style --
        # model_copy with `update`, never mutate the Pydantic model directly).
        updated_claims: list[Claim] = []
        for claim in claims:
            new_entities: list[EntityMention] = []
            changed = False
            for mention in claim.entities:
                concept_id = concept_id_by_key.get(_mention_key(mention.entity_type, mention.text))
                if concept_id and mention.concept_id != concept_id:
                    new_entities.append(mention.model_copy(update={"concept_id": concept_id}))
                    changed = True
                else:
                    new_entities.append(mention)
            updated_claims.append(claim.model_copy(update={"entities": new_entities}) if changed else claim)

        return updated_claims, concepts


# --- Edge-Type Classification for Self-Extracted Claims ---
# Orchestrates a claim relation classifier and a rule-based graph consistency check.

# Rhetorical-type compatibility matrix for CSAbstruct 5-class schema:
# BACKGROUND and OTHER are excluded from claim-level graph comparisons.
# Pairs must match METHOD, RESULT, or OBJECTIVE to be compared.
_RHETORICAL_COMPATIBLE_PAIRS: set[frozenset[str]] = {
    frozenset({RhetoricalType.METHOD.value}),
    frozenset({RhetoricalType.RESULT.value}),
    frozenset({RhetoricalType.OBJECTIVE.value}),
}


def _rhetorical_types_compatible(type_a: RhetoricalType, type_b: RhetoricalType) -> bool:
    if type_a in (RhetoricalType.BACKGROUND, RhetoricalType.OTHER) or type_b in (RhetoricalType.BACKGROUND, RhetoricalType.OTHER):
        return False
    return frozenset({type_a.value, type_b.value}) in _RHETORICAL_COMPATIBLE_PAIRS


def _claim_concept_ids(claim: Claim) -> set[str]:
    return {mention.concept_id for mention in claim.entities if mention.concept_id}


def _generate_candidate_pairs(claims: list[Claim]) -> list[tuple[ClaimPair, str, str]]:
    """Generate candidate edges between claim pairs that (i) share >=1 canonical
    concept and (ii) have compatible rhetorical types. Restricted to cross-paper pairs.

    Returns (ClaimPair, source_claim_id, target_claim_id) so the caller can build a GraphEdge.
    """

    candidates: list[tuple[ClaimPair, str, str]] = []
    for i, claim_a in enumerate(claims):
        concepts_a = _claim_concept_ids(claim_a)
        if not concepts_a:
            continue
        for claim_b in claims[i + 1 :]:
            if claim_a.paper_id == claim_b.paper_id:
                continue
            if not _rhetorical_types_compatible(claim_a.rhetorical_type, claim_b.rhetorical_type):
                continue
            shared = concepts_a & _claim_concept_ids(claim_b)
            if not shared:
                continue
            pair = ClaimPair(
                claim_a=claim_a.text,
                claim_b=claim_b.text,
                paper_a_id=claim_a.paper_id,
                paper_b_id=claim_b.paper_id,
                concept=next(iter(shared)),
            )
            candidates.append((pair, claim_a.claim_id, claim_b.claim_id))
    return candidates


class EdgeClassificationAgent:
    """CandidatePairGenerator -> ClaimClassifier -> GraphConsistencyEngine.
    UNRELATED-classified pairs never become a GraphEdge — only SUPPORTS/CONTRADICTS/EXTENDS
    carry real graph meaning. A classification failure for one pair is isolated.
    """

    def __init__(self, classifier: Optional[ClaimClassifier] = None) -> None:
        self.classifier = classifier or ClaimClassifier()

    async def run(self, claims: list[Claim]) -> tuple[list[GraphEdge], ConsistencyReport]:
        candidates = _generate_candidate_pairs(claims)
        edges: list[GraphEdge] = []
        for pair, source_claim_id, target_claim_id in candidates:
            try:
                prediction = await self.classifier.classify(pair)
            except Exception:
                continue
            if prediction.predicted_label == ClaimRelationEnum.UNRELATED:
                continue
            edges.append(
                GraphEdge(
                    source_claim_id=source_claim_id,
                    target_claim_id=target_claim_id,
                    relation=prediction.predicted_label,
                    confidence=prediction.confidence,
                    rationale=prediction.reasoning,
                )
            )
        return edges, check_consistency(edges)


class SynthesisSignature(dspy.Signature):
    """Identify open research gaps from paper claims — questions or directions the
    given claims do NOT yet address. For each gap, if it corresponds to one of the
    given canonical concepts, include that concept's concept_id; otherwise leave it
    null. Consensus/contradiction/extension between papers are NOT this agent's job —
    those come directly from the evidence graph's typed edges (see EdgeClassificationAgent).
    Return JSON only.
    """

    question = dspy.InputField()
    extractions_json = dspy.InputField()
    concepts_json = dspy.InputField(desc="Canonical concepts already resolved for this run.")
    synthesis_json = dspy.OutputField(
        desc='JSON object: {"open_gaps": [{"text": str, "concept_id": str|null}]}'
    )


class GraphConditionedWriterSignature(dspy.Signature):
    """Write an academic-style related work section in markdown, grounded ONLY in the
    given evidence graph (claims with paper_id, and typed edges between them). Every
    inline citation [Rn] you use MUST correspond to a paper_id that appears in
    claims_json for a claim you are actually discussing in that sentence — never cite
    a paper for content it doesn't have a claim about, and never invent content beyond
    what claims_json/edges_json state.

    Hard rules:
    1. NEVER attach a citation label to a sentence about an open research gap or future
       work (see open_gaps_json) — a gap is an absence of evidence, not a paper's claim.
    2. For a compound sentence describing claims from two different papers, place each
       citation label immediately after the specific clause it supports — do not merge
       both labels at the end of the sentence when only one paper supports each half.
    3. Use SUPPORTS/CONTRADICTS/EXTENDS edges (edges_json) as the source of truth for
       describing consensus, contradiction, and extension between papers.
    """

    question = dspy.InputField()
    claims_json = dspy.InputField(desc="Graph nodes: claim_id, paper_id, text, rhetorical_type.")
    edges_json = dspy.InputField(desc="Graph edges: source_claim_id, target_claim_id, relation.")
    open_gaps_json = dspy.InputField(desc="Open research gap candidates — never cite these.")
    bibliography_json = dspy.InputField()
    markdown = dspy.OutputField(
        desc="Markdown only. Use inline citation labels like [R1], [R2]. End with a '## References' section listing the labels."
    )


class SynthesisAgent(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(SynthesisSignature)

    def forward(
        self, question: str, extractions: list[Claim], concepts: list[CanonicalConcept]
    ) -> SynthesisOutput:
        prediction = self.predictor(
            question=question,
            extractions_json=json.dumps([item.model_dump(mode="json") for item in extractions], indent=2),
            concepts_json=json.dumps([concept.model_dump(mode="json") for concept in concepts], indent=2),
        )
        return parse_json_payload(prediction.synthesis_json, SynthesisSchema)


_CITATION_TAG_PATTERN = re.compile(r"\[R(\d+)\]")


def _extract_citation_labels(text: str) -> list[str]:
    return [f"R{match}" for match in _CITATION_TAG_PATTERN.findall(text)]


def _flag_untraceable_citations(markdown: str, label_to_paper_id: dict[str, str], valid_paper_ids: set[str]) -> list[str]:
    """Structural flag pass at generate time (distinct from post-hoc NLI verification).
    A citation is untraceable if its paper has no Claim at all in the evidence graph.
    """

    body = markdown.split("## References", 1)[0]
    flags: list[str] = []
    for label in dict.fromkeys(_extract_citation_labels(body)):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None or paper_id not in valid_paper_ids:
            flags.append(f"Citation [{label}] does not trace to any claim in the evidence graph.")
    return flags


class WriterAgent(dspy.Module):
    """Graph-conditioned Writer: reads the evidence graph (Claim nodes with paper_id,
    GraphEdge relations) to draft a grounded Related Work section.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(GraphConditionedWriterSignature)

    def forward(
        self,
        question: str,
        claims: list[Claim],
        edges: list[GraphEdge],
        open_gaps: list[OpenGapCandidate],
        papers: list[Paper],
    ) -> RelatedWorkDraft:
        bibliography = [
            {
                "label": f"R{index}",
                "paper_id": paper.id,
                "title": paper.title,
                "year": paper.year,
                "source": paper.source,
                "url": paper.url,
            }
            for index, paper in enumerate(papers, start=1)
        ]
        claims_payload = [
            {
                "claim_id": claim.claim_id,
                "paper_id": claim.paper_id,
                "text": claim.text,
                "rhetorical_type": claim.rhetorical_type.value,
            }
            for claim in claims
        ]
        edges_payload = [
            {
                "source_claim_id": edge.source_claim_id,
                "target_claim_id": edge.target_claim_id,
                "relation": edge.relation.value,
            }
            for edge in edges
        ]
        prediction = self.predictor(
            question=question,
            claims_json=json.dumps(claims_payload, indent=2),
            edges_json=json.dumps(edges_payload, indent=2),
            open_gaps_json=json.dumps([gap.model_dump(mode="json") for gap in open_gaps], indent=2),
            bibliography_json=json.dumps(bibliography, indent=2),
        )
        markdown = prediction.markdown.strip()

        label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
        valid_paper_ids = {claim.paper_id for claim in claims}
        flags = _flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids)

        return RelatedWorkDraft(markdown=markdown, citation_flags=flags)


class ResearchPipeline:
    def __init__(
        self,
        settings: Settings,
        search_agent: Optional[SearchAgent] = None,
        extraction_agent: Optional[ExtractionAgent] = None,
        concept_agent: Optional[ConceptAlignmentAgent] = None,
        edge_agent: Optional[EdgeClassificationAgent] = None,
        synthesis_agent: Optional[SynthesisAgent] = None,
        writer_agent: Optional[WriterAgent] = None,
        citation_verification_agent: Optional[CitationVerificationAgent] = None,
        artifact_store: Optional[QdrantArtifactStore] = None,
        outline_builder: Optional[OutlineBuilder] = None,
    ) -> None:
        self.settings = settings
        self.outline_builder = outline_builder or (build_outline if settings.outline_enabled else None)
        self.embedder = EmbeddingService(settings)
        self.search_agent = search_agent or SearchAgent(
            settings.semantic_scholar_api_key, settings=settings, embedder=self.embedder
        )
        self.extraction_agent = extraction_agent or ExtractionAgent()
        self.concept_agent = concept_agent or ConceptAlignmentAgent(
            embedder=self.embedder,
            pair_scorer=SciCoPairScorer.get_instance(settings.scico_pair_model) if settings.scico_pair_model else None,
            same_threshold=settings.concept_same_threshold,
            parent_threshold=settings.concept_parent_threshold,
            linkage=settings.concept_linkage,
        )
        self.edge_agent = edge_agent or EdgeClassificationAgent()
        self.synthesis_agent = synthesis_agent or SynthesisAgent()
        self.writer_agent = writer_agent or WriterAgent()
        self.citation_verification_agent = citation_verification_agent or CitationVerificationAgent(embedder=self.embedder)
        self.artifact_store = artifact_store or QdrantArtifactStore(settings.qdrant_url, embedder=self.embedder)

    async def run(
        self,
        report_id: str,
        question: str,
        status: StatusCallback,
        console_log: bool = True,
        pipeline_mode: Literal["full", "flat"] = "full",
    ) -> ResearchReport:
        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=self.settings.pipeline_log_dir,
            console_output=console_log,
        )
        logger.start_pipeline()
        current_agent = "Pipeline"

        try:
            with dspy_context(self.settings):
                await status(StatusEvent(event="queued", message="Research request accepted.", report_id=report_id))

                # --- [1/7] SearchAgent ---
                current_agent = "SearchAgent"
                logger.start_agent("SearchAgent", 1, 7, inputs={"question": question, "limit": 10})
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SearchAgent",
                        message="Searching Semantic Scholar and arXiv.",
                        report_id=report_id,
                    )
                )
                search_results: SearchResults = await self.search_agent.run(question, limit=10)
                papers = search_results.papers
                warnings = list(search_results.warnings)
                query_plan = search_results.query_plan
                if query_plan is not None:
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message="Search queries: " + " | ".join(query_plan.queries),
                            report_id=report_id,
                            data={"query_plan": query_plan.model_dump()},
                        )
                    )
                for warning in search_results.warnings:
                    logger.log_warning("SearchAgent", warning)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message=warning,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "SearchAgent",
                    1,
                    7,
                    outputs={
                        "total_papers": len(papers),
                        "sources": {
                            "semantic_scholar": sum(1 for p in papers if p.source == "semantic_scholar"),
                            "arxiv": sum(1 for p in papers if p.source == "arxiv"),
                        },
                        "warnings": search_results.warnings,
                        "query_plan": query_plan.model_dump() if query_plan else None,
                        "papers": papers,
                    },
                    summary_msg=f"Collected {len(papers)} unique papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SearchAgent",
                        message=f"Collected {len(papers)} unique papers.",
                        report_id=report_id,
                        data={"paper_count": len(papers), "warnings": search_results.warnings},
                    )
                )

                # --- [2/7] ExtractionAgent ---
                current_agent = "ExtractionAgent"
                logger.start_agent(
                    "ExtractionAgent",
                    2,
                    7,
                    inputs={
                        "question": question,
                        "papers_count": len(papers),
                        "papers": [{"id": p.id, "title": p.title} for p in papers],
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="ExtractionAgent",
                        message="Extracting structured findings from abstracts.",
                        report_id=report_id,
                    )
                )
                extractions: list[Claim] = []
                for index, paper in enumerate(papers, start=1):
                    paper_start = time.time()
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="ExtractionAgent",
                            message=f"Processing abstract {index}/{len(papers)}.",
                            report_id=report_id,
                            data={"paper_title": paper.title, "index": index, "total": len(papers)},
                        )
                    )
                    try:
                        paper_claims = self.extraction_agent(question, paper)
                        extractions.extend(paper_claims)
                        paper_duration = time.time() - paper_start
                        logger.log_paper_extraction(index, len(papers), paper, paper_claims, paper_duration)
                    except Exception as exc:
                        warning = f"ExtractionAgent failed for paper {paper.id} ({paper.title}): {exc}"
                        warnings.append(warning)
                        logger.log_warning("ExtractionAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="ExtractionAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True, "paper_id": paper.id},
                            )
                        )

                logger.end_agent(
                    "ExtractionAgent",
                    2,
                    7,
                    outputs={
                        "total_claims": len(extractions),
                        "claims_by_type": {
                            rtype.value: sum(1 for c in extractions if c.rhetorical_type == rtype)
                            for rtype in RhetoricalType
                        },
                        "claims": extractions,
                    },
                    summary_msg=f"Extracted {len(extractions)} claims from {len(papers)} papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="ExtractionAgent",
                        message=f"Extracted {len(extractions)} claims across {len(papers)} papers.",
                        report_id=report_id,
                    )
                )

                if pipeline_mode == "flat":
                    # --- [Baseline-Flat Mode: 0% Graph Components] ---
                    concepts: list[CanonicalConcept] = []
                    edges: list[GraphEdge] = []
                    consistency_report = ConsistencyReport(is_consistent=True, violations=[])
                    logger.log_warning("Pipeline", "Running in Baseline-Flat mode: skipping ConceptAlignment and EdgeClassification.")
                else:
                    # --- [3/7] ConceptAlignmentAgent ---
                    current_agent = "ConceptAlignmentAgent"
                    logger.start_agent(
                        "ConceptAlignmentAgent",
                        3,
                        7,
                        inputs={"claims_count": len(extractions), "papers_count": len(papers)},
                    )
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="ConceptAlignmentAgent",
                            message="Aligning entity mentions into canonical concepts across papers.",
                            report_id=report_id,
                        )
                    )
                    extractions, concepts = await self.concept_agent(papers, extractions)
                    logger.end_agent(
                        "ConceptAlignmentAgent",
                        3,
                        7,
                        outputs={
                            "concepts_count": len(concepts),
                            "concepts": concepts,
                            "updated_claims": extractions,
                        },
                        summary_msg=f"Resolved {len(concepts)} canonical concepts",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="ConceptAlignmentAgent",
                            message=f"Resolved {len(concepts)} canonical concepts.",
                            report_id=report_id,
                            data={"concept_count": len(concepts)},
                        )
                    )

                    # --- [4/7] EdgeClassificationAgent ---
                    current_agent = "EdgeClassificationAgent"
                    logger.start_agent(
                        "EdgeClassificationAgent",
                        4,
                        7,
                        inputs={"claims_count": len(extractions), "concepts_count": len(concepts)},
                    )
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="EdgeClassificationAgent",
                            message="Classifying candidate claim-pair relations into the evidence graph.",
                            report_id=report_id,
                        )
                    )
                    edges, consistency_report = await self.edge_agent.run(extractions)
                    logger.end_agent(
                        "EdgeClassificationAgent",
                        4,
                        7,
                        outputs={
                            "edges_count": len(edges),
                            "edges": edges,
                            "consistency_report": consistency_report,
                        },
                        summary_msg=f"Built {len(edges)} graph edges ({len(consistency_report.violations)} consistency flags)",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="EdgeClassificationAgent",
                            message=f"Built {len(edges)} graph edges ({len(consistency_report.violations)} consistency flags).",
                            report_id=report_id,
                            data={"edge_count": len(edges), "violation_count": len(consistency_report.violations)},
                        )
                    )

                # --- [5/7] OutlineAgent (DEC-ARCH-11; VERA only, skipped in Baseline-Flat mode) ---
                outline: Optional[Outline] = None
                if pipeline_mode == "full" and self.outline_builder is not None:
                    current_agent = "OutlineAgent"
                    logger.start_agent("OutlineAgent", 5, 7, inputs={"question": question, "papers_count": len(papers)})
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="OutlineAgent",
                            message="Planning the intent-driven outline and assigning papers to sections.",
                            report_id=report_id,
                        )
                    )
                    try:
                        outline = await self.outline_builder(question, papers, self.settings)
                    except Exception as exc:  # outline is not used by the writer yet: degrade to a warning
                        warning = f"Outline generation failed: {exc}"
                        warnings.append(warning)
                        logger.log_warning("OutlineAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="OutlineAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True},
                            )
                        )
                    if outline is not None:
                        for outline_warning in outline.warnings:
                            warnings.append(outline_warning)
                            logger.log_warning("OutlineAgent", outline_warning)
                    logger.end_agent(
                        "OutlineAgent",
                        5,
                        7,
                        outputs={"outline": outline},
                        summary_msg=(
                            f"Outline with {len(outline.sections)} sections" if outline else "Outline unavailable"
                        ),
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="OutlineAgent",
                            message=(
                                f"Outline with {len(outline.sections)} sections." if outline else "Outline unavailable."
                            ),
                            report_id=report_id,
                            data=outline.diagnostics if outline else {},
                        )
                    )

                # --- [6/7] SynthesisAgent ---
                current_agent = "SynthesisAgent"
                logger.start_agent(
                    "SynthesisAgent",
                    6,
                    7,
                    inputs={"question": question, "claims_count": len(extractions), "concepts_count": len(concepts)},
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SynthesisAgent",
                        message="Synthesizing consensus, contradictions, and gaps.",
                        report_id=report_id,
                    )
                )
                synthesis = self.synthesis_agent(question, extractions, concepts)
                synthesis, removed_gap_texts = filter_valid_open_gaps(synthesis, concepts)
                for removed_text in removed_gap_texts:
                    warning = f"Rejected fake open_gap covered by a more specific concept: {removed_text}"
                    warnings.append(warning)
                    logger.log_warning("SynthesisAgent", warning)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SynthesisAgent",
                            message=warning,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "SynthesisAgent",
                    6,
                    7,
                    outputs={
                        "synthesis": synthesis,
                        "removed_fake_gaps": removed_gap_texts,
                    },
                    summary_msg=f"Identified {len(synthesis.open_gaps)} open gaps",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SynthesisAgent",
                        message="Synthesis completed.",
                        report_id=report_id,
                    )
                )

                # --- [7/7] WriterAgent ---
                current_agent = "WriterAgent"
                logger.start_agent(
                    "WriterAgent",
                    7,
                    7,
                    inputs={
                        "question": question,
                        "claims_count": len(extractions),
                        "edges_count": len(edges),
                        "open_gaps_count": len(synthesis.open_gaps),
                        "papers_count": len(papers),
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="WriterAgent",
                        message="Drafting related work section.",
                        report_id=report_id,
                    )
                )
                draft = self.writer_agent(question, extractions, edges, synthesis.open_gaps, papers)
                for flag in draft.citation_flags:
                    warnings.append(flag)
                    logger.log_warning("WriterAgent", flag)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="WriterAgent",
                            message=flag,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "WriterAgent",
                    7,
                    7,
                    outputs={
                        "markdown": draft.markdown,
                        "citation_flags": draft.citation_flags,
                    },
                    summary_msg="Related work draft completed",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="WriterAgent",
                        message="Related work draft completed.",
                        report_id=report_id,
                    )
                )

                # --- [Temporarily Disabled] CitationVerificationAgent ---
                citation_verification = None

                # --- Assembly & Persistence ---
                current_agent = "Persistence"
                report = ResearchReport(
                    id=report_id,
                    question=question,
                    papers=papers,
                    extractions=extractions,
                    concepts=concepts,
                    edges=edges,
                    consistency_report=consistency_report,
                    citation_verification=citation_verification,
                    outline=outline,
                    synthesis=synthesis,
                    related_work_markdown=draft.markdown,
                    warnings=warnings,
                    references=[
                        ReportReference(
                            label=f"R{index}",
                            paper_id=paper.id,
                            title=paper.title,
                            source=paper.source,
                            year=paper.year,
                            url=paper.url,
                        )
                        for index, paper in enumerate(papers, start=1)
                    ],
                )
                try:
                    await self.artifact_store.store_papers(report.id, papers, extractions)
                    await self.artifact_store.store_report(report)
                except Exception as exc:
                    persistence_warn = f"Artifact persistence warning: {exc}"
                    warnings.append(persistence_warn)
                    logger.log_warning("QdrantArtifactStore", persistence_warn)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="QdrantArtifactStore",
                            message=persistence_warn,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )

                await status(
                    StatusEvent(
                        event="done",
                        message="Research pipeline finished.",
                        report_id=report_id,
                        data={"report": report.model_dump(mode="json")},
                    )
                )
                logger.end_pipeline(report=report, success=True)
                return report

        except Exception as exc:
            logger.log_error(current_agent, exc)
            logger.end_pipeline(success=False, error_msg=str(exc))
            raise
