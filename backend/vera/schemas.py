"""
Unified data models and schemas for VERA (Discovery, Synthesis, Verification, and Pipeline).
All schemas are pure Pydantic V2 models without any ORM / Database couplings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RetrievalMode(str, Enum):
    SEMANTIC_SCHOLAR = "SEMANTIC_SCHOLAR"
    ARXIV_API = "ARXIV_API"
    OPENALEX = "OPENALEX"
    CROSSREF = "CROSSREF"


class QueryRetrievalStatus(str, Enum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    COMPLETED_EMPTY = "COMPLETED_EMPTY"
    FAILED = "FAILED"


class RunStatus(str, Enum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    FAILED = "FAILED"


# Backward-compatible run status aliases
DiscoveryRunStatus = RunStatus
SynthesisStatus = RunStatus
VerificationRunStatus = RunStatus
PipelineRunStatus = RunStatus


class ExtractionConfidence(str, Enum):
    HIGH = "HIGH"
    LOW = "LOW"


class ClusterSchemaType(str, Enum):
    CLUSTER_CONDITIONED = "cluster_conditioned"
    GENERIC = "generic"


class EntailmentLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONFLICTING = "CONFLICTING"


class BibliographicCheckLabel(str, Enum):
    VALID_CITATION = "VALID_CITATION"
    INVALID_CITATION = "INVALID_CITATION"


class JudgePath(str, Enum):
    NLI_GATE = "nli_gate"
    LLM_JUDGE = "llm_judge"


# ---------------------------------------------------------------------------
# Layer 1: Discovery Schemas
# ---------------------------------------------------------------------------


class DiscoveryQueryResponse(BaseModel):
    query_id: str
    query_text: str
    retrieval_status: QueryRetrievalStatus
    retrieved_count: int = 0


class DiscoveryPaperResponse(BaseModel):
    doi: str
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    published_date: Optional[str] = None
    updated_date: Optional[str] = None
    primary_category: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    entry_url: Optional[str] = None
    citation_count: int = 0
    relevance_score: float = 0.0
    score_input_basis: Dict[str, Any] = Field(default_factory=dict)
    matched_query_ids: List[str] = Field(default_factory=list)
    retrieval_modes: List[RetrievalMode] = Field(default_factory=list)


class DiscoveryRunOptions(BaseModel):
    max_papers: int = 3
    semantic_scholar_limit: int = 10
    arxiv_limit: int = 10


class DiscoveryRunRequest(BaseModel):
    research_question: str
    options: Optional[DiscoveryRunOptions] = None


class DiscoveryRunResponse(BaseModel):
    discovery_run_id: str
    status: DiscoveryRunStatus
    research_question: str
    queries: List[DiscoveryQueryResponse] = Field(default_factory=list)
    papers: List[DiscoveryPaperResponse] = Field(default_factory=list)
    total_papers: int = 0
    warnings: List[str] = Field(default_factory=list)
    error: Optional[Dict[str, Any]] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None


# ---------------------------------------------------------------------------
# Layer 2: Synthesis Schemas
# ---------------------------------------------------------------------------


class PaperInputSchema(BaseModel):
    paper_doi: str
    title: str
    abstract: Optional[str] = None
    published_date: Optional[str] = None
    citation_count: int = 0
    rank_position: int = 1
    relevance_score: float = 0.0


class DynamicField(BaseModel):
    field_name: str
    field_value: Optional[str] = None
    sentence_id: Optional[str] = None
    confidence: Optional[ExtractionConfidence] = ExtractionConfidence.HIGH


class PaperExtraction(BaseModel):
    paper_doi: str
    cluster_id: Optional[str] = None
    finding: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[str] = None
    dataset: Optional[str] = None
    method: Optional[str] = None
    dynamic_fields: List[DynamicField] = Field(default_factory=list)
    extraction_confidence: ExtractionConfidence = ExtractionConfidence.HIGH
    sentence_provenance: Dict[str, str] = Field(default_factory=dict)


class ClusterMember(BaseModel):
    paper_doi: str
    rank_position: int = 1
    is_representative: bool = False


class ExtractionCluster(BaseModel):
    cluster_id: str
    cluster_label: str
    cluster_fields: List[str] = Field(default_factory=list)
    schema_used: ClusterSchemaType = ClusterSchemaType.CLUSTER_CONDITIONED
    members: List[ClusterMember] = Field(default_factory=list)
    is_boundary_case: bool = False


class ComparisonCell(BaseModel):
    paper_doi: str
    method: Optional[str] = None
    metric_value: Optional[str] = None
    finding: Optional[str] = None


class ComparisonSubGroup(BaseModel):
    subgroup_id: str
    metric_name: str
    dataset: Optional[str] = None
    comparable: bool = False
    cells: List[ComparisonCell] = Field(default_factory=list)


class ClusterComparisonTable(BaseModel):
    cluster_id: str
    subgroups: List[ComparisonSubGroup] = Field(default_factory=list)


class ComparisonTable(BaseModel):
    clusters: List[ClusterComparisonTable] = Field(default_factory=list)


class SectionRelinkMap(BaseModel):
    mapping: Dict[str, List[str]] = Field(default_factory=dict)


class NarrativeSentence(BaseModel):
    sentence_id: str
    section_title: str
    text: str
    cited_paper_dois: List[str] = Field(default_factory=list)


class NarrativeSynthesis(BaseModel):
    sections: List[Dict[str, Any]] = Field(default_factory=list)
    sentences: List[NarrativeSentence] = Field(default_factory=list)
    missing_papers: List[str] = Field(default_factory=list)


class SynthesisResponse(BaseModel):
    status: SynthesisStatus = SynthesisStatus.COMPLETED
    extractions: List[PaperExtraction] = Field(default_factory=list)
    clusters: List[ExtractionCluster] = Field(default_factory=list)
    comparison_table: ComparisonTable = Field(default_factory=ComparisonTable)
    section_relink_map: Optional[SectionRelinkMap] = None
    narrative: NarrativeSynthesis = Field(default_factory=NarrativeSynthesis)
    warning_data: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Layer 3: Verification Schemas
# ---------------------------------------------------------------------------


class ProcessContext(BaseModel):
    process_id: str
    p_id_to_doi_map: Dict[str, str] = Field(default_factory=dict)
    doi_to_paper_map: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    retracted_dois: List[str] = Field(default_factory=list)


class BibliographicCheckResult(BaseModel):
    claim_span_id: str
    p_id: str
    doi: str
    label: BibliographicCheckLabel
    reason: Optional[str] = None
    retraction_flag: bool = False


class AtomicClaim(BaseModel):
    claim_id: str
    text: str
    p_ids: List[str] = Field(default_factory=list)
    section_title: Optional[str] = None
    source_span_offset: Optional[Tuple[int, int]] = None


class EvidencePassage(BaseModel):
    sentence_id: str
    text: str
    paper_doi: str
    score: float = 0.0


class StructuredEvidenceRef(BaseModel):
    metric_name: str
    dataset: Optional[str] = None
    comparable: bool = False
    cells: List[Dict[str, Any]] = Field(default_factory=list)


class EntailmentResult(BaseModel):
    claim_id: str
    label: EntailmentLabel
    confidence: float = 1.0
    primary_sentence_id: Optional[str] = None
    judge_path: JudgePath = JudgePath.LLM_JUDGE


class ConflictFlag(BaseModel):
    claim_id: str
    conflict_intensity: int = 0
    conflict_description: Optional[str] = None


class VerificationClaimView(BaseModel):
    claim_id: str
    claim_text: str
    label: EntailmentLabel
    confidence: float = 1.0
    evidence_snippet: Optional[str] = None
    explanation: Optional[str] = None
    source_paper: Optional[str] = None
    conflict_flag: Optional[ConflictFlag] = None


class VerificationRunResponse(BaseModel):
    process_id: str
    status: VerificationRunStatus = VerificationRunStatus.COMPLETED
    claims: List[VerificationClaimView] = Field(default_factory=list)
    integrity_warnings: List[BibliographicCheckResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# End-to-End Pipeline Schemas
# ---------------------------------------------------------------------------


class PipelineRunRequest(BaseModel):
    query: str
    max_papers: int = 3
    output_dir: Optional[str] = None


class PipelineRunResult(BaseModel):
    run_id: str
    query: str
    status: PipelineRunStatus = PipelineRunStatus.COMPLETED
    discovery: DiscoveryRunResponse
    synthesis: SynthesisResponse
    verification: VerificationRunResponse
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
