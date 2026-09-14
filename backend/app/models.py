from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    source: Literal["semantic_scholar", "arxiv"]
    url: Optional[str] = None
    year: Optional[int] = None
    authors: list[str] = Field(default_factory=list)
    doi: Optional[str] = None


class PaperExtraction(BaseModel):
    paper_id: str
    title: str
    claims: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    results: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# --- RQ2 Sprint 1: Data Adapter & Schema Foundation ---
# (prerequisite for RQ1 Sprint 1's GraphEdge, which reuses ClaimRelationEnum)


class ClaimRelationEnum(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    EXTENDS = "EXTENDS"
    UNRELATED = "UNRELATED"


class ClaimPair(BaseModel):
    claim_a: str
    claim_b: str
    paper_a_id: str
    paper_b_id: str
    concept: str


class ClaimRelationPrediction(BaseModel):
    pair: ClaimPair
    predicted_label: ClaimRelationEnum
    confidence: float
    reasoning: str


class GraphConsistencyViolationType(str, Enum):
    UNBALANCED_CYCLE = "UNBALANCED_CYCLE"
    TRANSITIVITY_CONFLICT = "TRANSITIVITY_CONFLICT"
    INVERSE_RELATION_MISMATCH = "INVERSE_RELATION_MISMATCH"
    SELF_LOOP_OR_MULTI_EDGE = "SELF_LOOP_OR_MULTI_EDGE"


class GraphConsistencyViolation(BaseModel):
    violation_type: GraphConsistencyViolationType
    involved_claim_ids: list[str]
    description: str


class ConsistencyReport(BaseModel):
    is_consistent: bool
    violations: list[GraphConsistencyViolation] = Field(default_factory=list)


# --- RQ1 Sprint 1: Extraction Schema Foundation ---
# Replaces the flat PaperExtraction schema for the evidence-graph pipeline.


class RhetoricalType(str, Enum):
    OWN_FINDING = "OWN_FINDING"
    OWN_METHOD = "OWN_METHOD"
    BACKGROUND_CLAIM = "BACKGROUND_CLAIM"
    LIMITATION = "LIMITATION"
    COMPARISON_TO_PRIOR_WORK = "COMPARISON_TO_PRIOR_WORK"


class EntityMention(BaseModel):
    text: str
    entity_type: Literal["Task", "Method", "Dataset", "Metric", "Generic"]
    span: tuple[int, int]
    concept_id: Optional[str] = None


class Claim(BaseModel):
    claim_id: str = Field(default_factory=lambda: str(uuid4()))
    paper_id: str
    text: str
    rhetorical_type: RhetoricalType
    entities: list[EntityMention] = Field(default_factory=list)


class CanonicalConcept(BaseModel):
    concept_id: str = Field(default_factory=lambda: str(uuid4()))
    member_mentions: list[EntityMention] = Field(default_factory=list)
    definition: str
    parent_concept_id: Optional[str] = None


class GraphEdge(BaseModel):
    edge_id: str = Field(default_factory=lambda: str(uuid4()))
    source_claim_id: str
    target_claim_id: str
    relation: ClaimRelationEnum
    confidence: float
    rationale: Optional[str] = None


class OpenGapCandidate(BaseModel):
    text: str
    concept_id: Optional[str] = None


class SynthesisOutput(BaseModel):
    open_gaps: list[OpenGapCandidate] = Field(default_factory=list)

    @field_validator("open_gaps", mode="before")
    @classmethod
    def _coerce_open_gaps(cls, v: Any) -> Any:
        if isinstance(v, list):
            coerced = []
            for item in v:
                if isinstance(item, str):
                    coerced.append({"text": item, "concept_id": None})
                else:
                    coerced.append(item)
            return coerced
        return v


class RelatedWorkDraft(BaseModel):
    markdown: str
    citation_flags: list[str] = Field(default_factory=list)


class ReportReference(BaseModel):
    label: str
    paper_id: str
    title: str
    source: Literal["semantic_scholar", "arxiv"]
    year: Optional[int] = None
    url: Optional[str] = None


class ResearchQuestionRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    runtime: Optional["RuntimeSettings"] = None


class RuntimeSettings(BaseModel):
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_temperature: Optional[float] = None
    embedding_backend: Optional[str] = None
    embedding_model: Optional[str] = None
    local_embedding_model: Optional[str] = None
    semantic_scholar_api_key: Optional[str] = None


class CitationVerdict(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    NEUTRAL = "NEUTRAL"


class CitationVerification(BaseModel):
    label: str
    paper_id: str
    sentence: str
    verdict: CitationVerdict
    confidence: float
    evidence_snippet: str = ""


class CitationVerificationReport(BaseModel):
    verifications: list[CitationVerification] = Field(default_factory=list)
    citation_precision: float = 0.0
    citation_recall: float = 0.0


class ResearchReport(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    papers: list[Paper]
    extractions: list[Claim] = Field(default_factory=list)
    concepts: list[CanonicalConcept] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    consistency_report: Optional[ConsistencyReport] = None
    citation_verification: Optional[CitationVerificationReport] = None
    synthesis: SynthesisOutput
    related_work_markdown: str
    warnings: list[str] = Field(default_factory=list)
    references: list[ReportReference] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("extractions", mode="before")
    @classmethod
    def _coerce_extractions(cls, v: Any) -> Any:
        if isinstance(v, list):
            coerced = []
            for item in v:
                if isinstance(item, dict) and "text" not in item:
                    paper_id = item.get("paper_id", "")
                    for m in item.get("methods", []):
                        coerced.append({"paper_id": paper_id, "text": m, "rhetorical_type": "OWN_METHOD"})
                    for f in item.get("findings", []):
                        coerced.append({"paper_id": paper_id, "text": f, "rhetorical_type": "OWN_FINDING"})
                    for l in item.get("limitations", []):
                        coerced.append({"paper_id": paper_id, "text": l, "rhetorical_type": "LIMITATION"})
                    for c in item.get("claims", []):
                        coerced.append({"paper_id": paper_id, "text": c, "rhetorical_type": "BACKGROUND_CLAIM"})
                else:
                    coerced.append(item)
            return coerced
        return v


class ReportSummary(BaseModel):
    id: str
    question: str
    created_at: datetime
    paper_count: int
    warning_count: int


class ReportSearchHit(BaseModel):
    report: ReportSummary
    score: float


class PublicRuntimeConfig(BaseModel):
    llm_provider: str
    llm_model: str
    llm_base_url: Optional[str] = None
    llm_temperature: float
    embedding_backend: str
    embedding_model: Optional[str] = None
    local_embedding_model: str
    semantic_scholar_api_key_configured: bool


class StatusEvent(BaseModel):
    event: Literal[
        "queued",
        "agent_started",
        "agent_progress",
        "agent_completed",
        "done",
        "error",
    ]
    message: str
    report_id: Optional[str] = None
    agent: Optional[str] = None
    data: dict = Field(default_factory=dict)


class SearchResults(BaseModel):
    papers: list[Paper]
    warnings: list[str] = Field(default_factory=list)
