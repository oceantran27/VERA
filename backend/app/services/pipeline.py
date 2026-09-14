from __future__ import annotations

import json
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
from app.services.graph_consistency import check_consistency
from app.services.hierarchy_resolution import filter_valid_open_gaps
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.rq2_claim_classifier import RQ2ClaimClassifier
from app.services.search import SearchAgent
from app.vector_store import QdrantArtifactStore

StatusCallback = Callable[[StatusEvent], Awaitable[None]]


class SynthesisSchema(SynthesisOutput):
    pass


class RelatedWorkSchema(RelatedWorkDraft):
    pass


# --- RQ1 Sprint 2: ExtractionAgent 3-step pipeline schemas ---


class EntityTaggingItem(BaseModel):
    text: str
    entity_type: Literal["Task", "Method", "Dataset", "Metric", "Generic"]
    start: int
    end: int


class EntityTaggingSchema(BaseModel):
    entities: list[EntityTaggingItem] = Field(default_factory=list)


class ClaimSegmentationItem(BaseModel):
    text: str
    rhetorical_type: RhetoricalType


class ClaimSegmentationSchema(BaseModel):
    claims: list[ClaimSegmentationItem] = Field(default_factory=list)


class EntityTaggingSignature(dspy.Signature):
    """Tag scientific entity mentions in a paper abstract. Return JSON only.

    Entity types: Task (the problem being solved), Method (a model/algorithm/technique),
    Dataset (a named corpus/benchmark), Metric (an evaluation measure), Generic (an
    unnamed mention of one of the above, e.g. "the proposed model" or "our dataset").
    `start`/`end` are character offsets into `abstract` (end exclusive).
    """

    abstract = dspy.InputField()
    entities_json = dspy.OutputField(
        desc='JSON object: {"entities": [{"text": str, "entity_type": '
        '"Task"|"Method"|"Dataset"|"Metric"|"Generic", "start": int, "end": int}]}'
    )


class ClaimSegmentationSignature(dspy.Signature):
    """Split a paper abstract into claim sentences/clauses and classify each by
    rhetorical function. Return JSON only.

    Rhetorical types: OWN_FINDING (a result the authors report), OWN_METHOD (what the
    authors built/did), BACKGROUND_CLAIM (established prior knowledge, not this paper's
    contribution), LIMITATION (a stated weakness/constraint of this work), or
    COMPARISON_TO_PRIOR_WORK (an explicit contrast against another paper/baseline).
    """

    abstract = dspy.InputField()
    claims_json = dspy.OutputField(
        desc='JSON object: {"claims": [{"text": str, "rhetorical_type": '
        '"OWN_FINDING"|"OWN_METHOD"|"BACKGROUND_CLAIM"|"LIMITATION"|"COMPARISON_TO_PRIOR_WORK"}]}'
    )


# PLACEHOLDER Fixed Few-Shot exemplars (rq1_spec.md §7.3, §1 Global Constraints).
# Hand-written for now to unblock the pipeline; must be replaced with exemplars
# curated from real SciERC/SciER data before these numbers are used for evaluation.
def _entity_tagging_demos() -> list[dspy.Example]:
    def build(abstract: str, mentions: list[tuple[str, str]]) -> dspy.Example:
        entities = []
        for text, entity_type in mentions:
            start = abstract.index(text)
            entities.append({"text": text, "entity_type": entity_type, "start": start, "end": start + len(text)})
        return dspy.Example(
            abstract=abstract,
            entities_json=json.dumps({"entities": entities}),
        ).with_inputs("abstract")

    return [
        build(
            "We propose GraphAlign, a graph neural network for cross-document coreference "
            "resolution. GraphAlign is evaluated on the SciCo benchmark and achieves 78.3 "
            "B-cubed F1, outperforming prior pairwise classifiers.",
            [
                ("GraphAlign", "Method"),
                ("cross-document coreference resolution", "Task"),
                ("SciCo benchmark", "Dataset"),
                ("B-cubed F1", "Metric"),
            ],
        ),
        build(
            "Our approach fine-tunes a pretrained transformer on a newly collected corpus of "
            "10,000 annotated scientific abstracts for claim extraction. The proposed model "
            "improves macro-F1 by 6 points over the strongest baseline.",
            [
                ("claim extraction", "Task"),
                ("a newly collected corpus of 10,000 annotated scientific abstracts", "Dataset"),
                ("The proposed model", "Generic"),
                ("macro-F1", "Metric"),
            ],
        ),
        build(
            "We introduce SciLink, a joint entity-relation extraction method for scientific "
            "text. SciLink is trained and evaluated on SciERC, and reports relation "
            "extraction accuracy alongside standard precision and recall.",
            [
                ("SciLink", "Method"),
                ("entity-relation extraction", "Task"),
                ("SciERC", "Dataset"),
                ("relation extraction accuracy", "Metric"),
                ("precision and recall", "Metric"),
            ],
        ),
    ]


def _claim_segmentation_demos() -> list[dspy.Example]:
    def build(abstract: str, claims: list[tuple[str, str]]) -> dspy.Example:
        return dspy.Example(
            abstract=abstract,
            claims_json=json.dumps(
                {"claims": [{"text": text, "rhetorical_type": rtype} for text, rtype in claims]}
            ),
        ).with_inputs("abstract")

    return [
        build(
            "Cross-document coreference resolution is a longstanding challenge in scientific "
            "literature synthesis. We propose GraphAlign, a graph neural network that models "
            "mention pairs jointly rather than independently. GraphAlign achieves 78.3 B-cubed "
            "F1 on SciCo, outperforming prior pairwise classifiers by 4 points. Our approach "
            "does not model higher-order cluster consistency, which we leave to future work.",
            [
                (
                    "Cross-document coreference resolution is a longstanding challenge in "
                    "scientific literature synthesis.",
                    "BACKGROUND_CLAIM",
                ),
                (
                    "We propose GraphAlign, a graph neural network that models mention pairs "
                    "jointly rather than independently.",
                    "OWN_METHOD",
                ),
                (
                    "GraphAlign achieves 78.3 B-cubed F1 on SciCo, outperforming prior pairwise "
                    "classifiers by 4 points.",
                    "OWN_FINDING",
                ),
                (
                    "Our approach does not model higher-order cluster consistency, which we "
                    "leave to future work.",
                    "LIMITATION",
                ),
            ],
        ),
        build(
            "Prior work on claim extraction relies on zero-shot prompting, which suffers from "
            "low precision on scientific text. Unlike these approaches, we use a fixed few-shot "
            "prompting strategy with a fine-tuned segmentation step. Our method improves macro-F1 "
            "by 6 points over the strongest zero-shot baseline.",
            [
                (
                    "Prior work on claim extraction relies on zero-shot prompting, which "
                    "suffers from low precision on scientific text.",
                    "BACKGROUND_CLAIM",
                ),
                (
                    "Unlike these approaches, we use a fixed few-shot prompting strategy with "
                    "a fine-tuned segmentation step.",
                    "COMPARISON_TO_PRIOR_WORK",
                ),
                (
                    "Our method improves macro-F1 by 6 points over the strongest zero-shot "
                    "baseline.",
                    "OWN_FINDING",
                ),
            ],
        ),
    ]


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _attach_entities_to_claims(
    paper_id: str,
    abstract: str,
    claim_items: list[ClaimSegmentationItem],
    entity_items: list[EntityTaggingItem],
) -> list[Claim]:
    """Deterministically attach tagged entities to the claim/sentence containing them.

    Entity tagging and claim segmentation are two independent LLM calls, so their
    reported character offsets cannot be trusted to agree with each other. Instead we
    recompute each claim's real span in the source abstract via substring search, then
    attach an entity if its (LLM-reported) span overlaps that recomputed claim span.
    """

    claims: list[Claim] = []
    cursor = 0
    for item in claim_items:
        start = abstract.find(item.text, cursor)
        if start == -1:
            start = abstract.find(item.text)
        claim_span = (start, start + len(item.text)) if start != -1 else None
        if claim_span is not None:
            cursor = claim_span[1]

        entities: list[EntityMention] = []
        for entity in entity_items:
            entity_span = (entity.start, entity.end)
            matches = (
                _spans_overlap(entity_span, claim_span)
                if claim_span is not None
                else entity.text in item.text
            )
            if matches:
                entities.append(
                    EntityMention(text=entity.text, entity_type=entity.entity_type, span=entity_span)
                )

        claims.append(
            Claim(
                paper_id=paper_id,
                text=item.text,
                rhetorical_type=item.rhetorical_type,
                entities=entities,
            )
        )
    return claims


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

    question = dspy.InputField()
    synthesis_json = dspy.InputField()
    bibliography_json = dspy.InputField()
    markdown = dspy.OutputField(
        desc="Markdown only. Use inline citation labels like [R1], [R2]. End with a '## References' section listing the labels."
    )


class ExtractionAgent(dspy.Module):
    """3-step, per-paper structured extraction (rq1_spec.md §7.3): entity tagging,
    claim segmentation + rhetorical typing, then deterministic entity-to-claim
    attachment. Not conditioned on `question` — structured extraction is designed to
    be objective per-abstract, unlike the old flat extraction which was query-guided.
    """

    def __init__(self) -> None:
        super().__init__()
        self.entity_tagger = dspy.Predict(EntityTaggingSignature)
        self.entity_tagger.demos = _entity_tagging_demos()
        self.claim_segmenter = dspy.ChainOfThought(ClaimSegmentationSignature)
        self.claim_segmenter.demos = _claim_segmentation_demos()

    def forward(self, question: str, paper: Paper) -> list[Claim]:
        entity_prediction = self.entity_tagger(abstract=paper.abstract)
        entity_result = parse_json_payload(entity_prediction.entities_json, EntityTaggingSchema)

        claim_prediction = self.claim_segmenter(abstract=paper.abstract)
        claim_result = parse_json_payload(claim_prediction.claims_json, ClaimSegmentationSchema)

        return _attach_entities_to_claims(
            paper_id=paper.id,
            abstract=paper.abstract,
            claim_items=claim_result.claims,
            entity_items=entity_result.entities,
        )


# --- RQ1 Sprint 4: Cross-Document Concept Alignment ---
# Definition-Augmented Relational Reasoning (arXiv:2409.15113), rq1_spec.md §8.1.

# PLACEHOLDER threshold — needs tuning once a real gold cluster set exists (§8.8);
# evaluation harness itself is out of scope for this sprint (no fabricated gold data).
_CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD = 0.75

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


class RelationalDefinitionSignature(dspy.Signature):
    """Given two singleton definitions of same-type entity mentions (possibly from
    different papers, possibly using different terminology), judge their relationship:
    SAME_CONCEPT (they refer to the identical underlying concept — should be merged),
    A_SUBSUMES_B (mention A is a broader/parent concept that mention B is a more
    specific instance/subtype of), B_SUBSUMES_A (the reverse), or UNRELATED (neither).
    Describe the (possibly asymmetric) relationship, then judge. Return JSON only.
    """

    mention_a_text = dspy.InputField()
    mention_a_definition = dspy.InputField()
    mention_b_text = dspy.InputField()
    mention_b_definition = dspy.InputField()
    decision_json = dspy.OutputField(
        desc='JSON object: {"verdict": "SAME_CONCEPT"|"A_SUBSUMES_B"|"B_SUBSUMES_A"|"UNRELATED", '
        '"relation_description": str}'
    )


class RelationalDefinitionSchema(BaseModel):
    verdict: Literal["SAME_CONCEPT", "A_SUBSUMES_B", "B_SUBSUMES_A", "UNRELATED"]
    relation_description: str


class ConceptAlignmentAgent(dspy.Module):
    """3-step cross-document concept alignment: singleton definition -> cheap
    embedding-similarity filter -> expensive relational definition for survivors only.

    Candidate pairs are restricted to matching `entity_type` (a Method is never
    compared against a Dataset). Exact-string matches (case-insensitive) are merged
    immediately via their normalized text, without any LLM/embedding call — only
    distinct-string mentions of the same type go through the filter+relational steps.
    Runs once, after all papers' Claims have been gathered (not per-paper).
    """

    def __init__(self, embedder: Optional[EmbeddingService] = None) -> None:
        super().__init__()
        self.embedder = embedder
        self.singleton_definer = dspy.Predict(BatchSingletonDefinitionSignature)
        self.relational_definer = dspy.Predict(RelationalDefinitionSignature)

    async def forward(
        self, papers: list[Paper], claims: list[Claim]
    ) -> tuple[list[Claim], list[CanonicalConcept]]:
        # 1. Group every mention occurrence by (entity_type, normalized text). This is
        # the exact-string dedup: identical mentions collapse into one group up front.
        groups: dict[_MentionKey, list[tuple[int, int]]] = {}
        contexts: dict[_MentionKey, tuple[str, str]] = {}
        for claim_index, claim in enumerate(claims):
            for entity_index, mention in enumerate(claim.entities):
                key = _mention_key(mention.entity_type, mention.text)
                groups.setdefault(key, []).append((claim_index, entity_index))
                contexts.setdefault(key, (mention.text, claim.text))

        keys = list(groups.keys())
        parent: dict[_MentionKey, _MentionKey] = {key: key for key in keys}

        def find(key: _MentionKey) -> _MentionKey:
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        def union(key_a: _MentionKey, key_b: _MentionKey) -> None:
            root_a, root_b = find(key_a), find(key_b)
            if root_a != root_b:
                parent[root_b] = root_a

        # 2. Batched Singleton definitions: 1 single LLM call for all K unique groups.
        definitions: dict[_MentionKey, str] = {}
        if keys:
            items = [
                {
                    "id": i,
                    "entity_text": contexts[key][0],
                    "entity_type": key[0],
                    "context_claim": contexts[key][1],
                }
                for i, key in enumerate(keys)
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
                    missing_ids = [i for i in range(len(keys)) if i not in candidate_map]
                    if missing_ids:
                        raise ValueError(f"LLM omitted definitions for entity IDs: {missing_ids}")
                    def_map = candidate_map
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == 2:
                        raise RuntimeError(
                            f"Batch Singleton Definition failed after 2 attempts for {len(keys)} entities: {last_error}"
                        ) from last_error

            for i, key in enumerate(keys):
                definitions[key] = def_map[i]

        # 3. Cheap embedding-similarity filter, restricted to matching entity_type.
        vector_by_key: dict[_MentionKey, list[float]] = {}
        if self.embedder is not None and self.embedder.enabled and len(keys) > 1:
            vectors = await self.embedder.embed_texts([definitions[key] for key in keys])
            vector_by_key = dict(zip(keys, vectors))

        candidate_pairs: list[tuple[_MentionKey, _MentionKey]] = []
        for i, key_a in enumerate(keys):
            for key_b in keys[i + 1 :]:
                if key_a[0] != key_b[0]:
                    continue
                if key_a in vector_by_key and key_b in vector_by_key:
                    similarity = _cosine_similarity(vector_by_key[key_a], vector_by_key[key_b])
                    if similarity >= _CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD:
                        candidate_pairs.append((key_a, key_b))
                else:
                    # No embedder configured (e.g. disabled) — fall back to comparing
                    # every same-type pair directly via the expensive step.
                    candidate_pairs.append((key_a, key_b))

        # 4. Expensive relational-definition step, only for survivors of step 3.
        # Subsumption edges (child_key, parent_key) are collected using PRE-union keys
        # and resolved to final cluster roots only after every union below has been
        # applied (a key's own cluster can still change via a *different* pair).
        subsumption_edges: list[tuple[_MentionKey, _MentionKey]] = []
        for key_a, key_b in candidate_pairs:
            try:
                prediction = self.relational_definer(
                    mention_a_text=contexts[key_a][0],
                    mention_a_definition=definitions[key_a],
                    mention_b_text=contexts[key_b][0],
                    mention_b_definition=definitions[key_b],
                )
                parsed = parse_json_payload(prediction.decision_json, RelationalDefinitionSchema)
                if parsed.verdict == "SAME_CONCEPT":
                    union(key_a, key_b)
                elif parsed.verdict == "A_SUBSUMES_B":
                    subsumption_edges.append((key_b, key_a))  # (child, parent)
                elif parsed.verdict == "B_SUBSUMES_A":
                    subsumption_edges.append((key_a, key_b))  # (child, parent)
            except Exception:
                continue

        # 5. Build final clusters from union-find connected components.
        clusters: dict[_MentionKey, list[_MentionKey]] = {}
        for key in keys:
            clusters.setdefault(find(key), []).append(key)

        concept_id_by_key: dict[_MentionKey, str] = {}
        concepts: list[CanonicalConcept] = []
        for root_key, member_keys in clusters.items():
            member_mentions = [
                claims[claim_index].entities[entity_index]
                for key in member_keys
                for claim_index, entity_index in groups[key]
            ]
            concept = CanonicalConcept(member_mentions=member_mentions, definition=definitions[root_key])
            concepts.append(concept)
            for key in member_keys:
                concept_id_by_key[key] = concept.concept_id

        # 5b. Resolve subsumption edges (Sprint 6, rq1_spec.md §8.4) into parent_concept_id,
        # using FINAL cluster roots. First-recorded parent wins on conflict.
        parent_concept_id_by_concept_id: dict[str, str] = {}
        for child_key, parent_key in subsumption_edges:
            child_concept_id = concept_id_by_key[find(child_key)]
            parent_concept_id = concept_id_by_key[find(parent_key)]
            if child_concept_id == parent_concept_id:
                continue  # merged into the same concept via a different pair — no hierarchy needed
            parent_concept_id_by_concept_id.setdefault(child_concept_id, parent_concept_id)

        if parent_concept_id_by_concept_id:
            concepts = [
                concept.model_copy(update={"parent_concept_id": parent_concept_id_by_concept_id[concept.concept_id]})
                if concept.concept_id in parent_concept_id_by_concept_id
                else concept
                for concept in concepts
            ]

        # 6. Write concept_id back onto each Claim's entities (in-place style —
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


# --- RQ1 Sprint 5: Edge-Type Classification for self-extracted claims ---
# rq1_spec.md §8.2. Depends on RQ2 Sprint 2 (GraphConsistencyEngine) and RQ2 Sprint 4
# (RQ2ClaimClassifier) above. Not a dspy.Module — orchestrates a raw-litellm classifier
# and a pure rule-based consistency check, neither of which are dspy.Predict-based.

# Rhetorical-type compatibility matrix (user-specified, not derivable from rq1_spec.md's
# single example alone): BACKGROUND_CLAIM is excluded from every comparison (prior
# knowledge, not this paper's contribution); everything else must match one of these
# unordered pairs to be worth comparing for SUPPORTS/CONTRADICTS/EXTENDS.
_RHETORICAL_COMPATIBLE_PAIRS: set[frozenset[str]] = {
    frozenset({RhetoricalType.OWN_FINDING.value}),
    frozenset({RhetoricalType.OWN_METHOD.value}),
    frozenset({RhetoricalType.OWN_FINDING.value, RhetoricalType.LIMITATION.value}),
    frozenset({RhetoricalType.OWN_METHOD.value, RhetoricalType.LIMITATION.value}),
    frozenset({RhetoricalType.COMPARISON_TO_PRIOR_WORK.value, RhetoricalType.OWN_FINDING.value}),
}


def _rhetorical_types_compatible(type_a: RhetoricalType, type_b: RhetoricalType) -> bool:
    if type_a == RhetoricalType.BACKGROUND_CLAIM or type_b == RhetoricalType.BACKGROUND_CLAIM:
        return False
    return frozenset({type_a.value, type_b.value}) in _RHETORICAL_COMPATIBLE_PAIRS


def _claim_concept_ids(claim: Claim) -> set[str]:
    return {mention.concept_id for mention in claim.entities if mention.concept_id}


def _generate_candidate_pairs(claims: list[Claim]) -> list[tuple[ClaimPair, str, str]]:
    """rq1_spec.md §8.2: candidate edge only when two claims (i) share >=1 canonical
    concept (Sprint 4) and (ii) have compatible rhetorical types. Restricted to
    cross-paper pairs — the evidence graph is about relations BETWEEN papers, not a
    paper's own internal narrative.

    Returns (ClaimPair, source_claim_id, target_claim_id) so the caller can build a
    GraphEdge — ClaimPair itself (RQ2 Sprint 1's schema) carries only text/paper_id,
    not claim_id.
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
    """CandidatePairGenerator -> RQ2ClaimClassifier -> GraphConsistencyEngine, once
    over the full list[Claim] (not per-paper). UNRELATED-classified pairs never become
    a GraphEdge — rq2_spec.md §6.4's Inverse Relation Matrix has no UNRELATED row, so
    only SUPPORTS/CONTRADICTS/EXTENDS carry real graph meaning. A classification
    failure for one pair is isolated (skip that pair) rather than aborting the batch.
    """

    def __init__(self, classifier: Optional[RQ2ClaimClassifier] = None) -> None:
        self.classifier = classifier or RQ2ClaimClassifier()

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
    """Sprint 7 structural flag pass (rq1_spec.md §9.1) — cheap, at generate time, NOT
    the semantic/NLI verification of Sprint 8. A citation is untraceable if its paper
    has no Claim at all in the evidence graph (e.g. that paper's extraction failed, per
    Sprint 2's per-paper fault isolation, yet it still appears in the bibliography since
    that's built from `papers`, not from `claims`).
    """

    body = markdown.split("## References", 1)[0]
    flags: list[str] = []
    for label in dict.fromkeys(_extract_citation_labels(body)):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None or paper_id not in valid_paper_ids:
            flags.append(f"Citation [{label}] does not trace to any claim in the evidence graph.")
    return flags


class WriterAgent(dspy.Module):
    """Graph-conditioned Writer (rq1_spec.md §9.1): reads the evidence graph (Claim
    nodes with paper_id, GraphEdge relations) directly instead of SynthesisAgent's old
    flat consensus/contradictions text — eliminates the "guess which paper" step that
    was the root cause of ungrounded citations.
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
    ) -> None:
        self.settings = settings
        self.embedder = EmbeddingService(settings)
        self.search_agent = search_agent or SearchAgent(settings.semantic_scholar_api_key)
        self.extraction_agent = extraction_agent or ExtractionAgent()
        self.concept_agent = concept_agent or ConceptAlignmentAgent(embedder=self.embedder)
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

                # --- [1/6] SearchAgent ---
                current_agent = "SearchAgent"
                logger.start_agent("SearchAgent", 1, 6, inputs={"question": question, "limit": 10})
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
                    6,
                    outputs={
                        "total_papers": len(papers),
                        "sources": {
                            "semantic_scholar": sum(1 for p in papers if p.source == "semantic_scholar"),
                            "arxiv": sum(1 for p in papers if p.source == "arxiv"),
                        },
                        "warnings": search_results.warnings,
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

                # --- [2/6] ExtractionAgent ---
                current_agent = "ExtractionAgent"
                logger.start_agent(
                    "ExtractionAgent",
                    2,
                    6,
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
                    6,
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

                # --- [3/6] ConceptAlignmentAgent ---
                current_agent = "ConceptAlignmentAgent"
                logger.start_agent(
                    "ConceptAlignmentAgent",
                    3,
                    6,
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
                    6,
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

                # --- [4/6] EdgeClassificationAgent ---
                current_agent = "EdgeClassificationAgent"
                logger.start_agent(
                    "EdgeClassificationAgent",
                    4,
                    6,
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
                    6,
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

                # --- [5/6] SynthesisAgent ---
                current_agent = "SynthesisAgent"
                logger.start_agent(
                    "SynthesisAgent",
                    5,
                    6,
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
                    5,
                    6,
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

                # --- [6/6] WriterAgent ---
                current_agent = "WriterAgent"
                logger.start_agent(
                    "WriterAgent",
                    6,
                    6,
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
                    6,
                    6,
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
