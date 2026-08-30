"""
Unified data models and schemas for VERA multi-agent architecture.
All schemas are pure Pydantic V2 models without any ORM / Database couplings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RetrievalMode(str, Enum):
    SEMANTIC_SCHOLAR = "SEMANTIC_SCHOLAR"
    ARXIV_API = "ARXIV_API"
    OPENALEX = "OPENALEX"
    CROSSREF = "CROSSREF"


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


# ---------------------------------------------------------------------------
# Status Events & Streaming Contracts
# ---------------------------------------------------------------------------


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
    data: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# SearchAgent Schemas
# ---------------------------------------------------------------------------


class Paper(BaseModel):
    id: str
    doi: str
    title: str
    abstract: str
    source: str = "semantic_scholar"
    url: Optional[str] = None
    year: Optional[int] = None
    published_date: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    citation_count: int = 0
    relevance_score: float = 0.0
    score_input_basis: Dict[str, Any] = Field(default_factory=dict)
    matched_query_ids: List[str] = Field(default_factory=list)


# Backward-compatible aliases
DiscoveryPaperResponse = Paper
PaperInputSchema = Paper


class SubQueryItem(BaseModel):
    id: str  # e.g., "Q1", "Q2", "Q3"
    intent: str  # Natural language semantic goal
    search_query: str  # Optimized academic keyword search string for search engines
    covers: List[str] = Field(default_factory=list)  # Covered dimensions/aspects


class SearchResults(BaseModel):
    papers: List[Paper] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    queries: List[str] = Field(default_factory=list)
    sub_queries: List[SubQueryItem] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    ambiguities: List[str] = Field(default_factory=list)


class SearchOptions(BaseModel):
    max_papers: int = 5
    semantic_scholar_limit: int = 10
    arxiv_limit: int = 10


# ---------------------------------------------------------------------------
# ExtractionAgent Schemas
# ---------------------------------------------------------------------------


class PaperExtraction(BaseModel):
    paper_id: str
    doi: str = ""
    title: str
    claims: List[str] = Field(default_factory=list)
    methods: List[str] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    results: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# SynthesisAgent Schemas
# ---------------------------------------------------------------------------


class ThematicCluster(BaseModel):
    cluster_id: str
    cluster_label: str
    paper_ids: List[str] = Field(default_factory=list)


# Backward compatibility alias
ExtractionCluster = ThematicCluster


class SynthesisOutput(BaseModel):
    clusters: List[ThematicCluster] = Field(default_factory=list)
    consensus: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    open_gaps: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# VerificationAgent & Claim Verification Schemas
# ---------------------------------------------------------------------------


class EntailmentLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONFLICTING = "CONFLICTING"


class VerifiedClaim(BaseModel):
    claim_id: str
    claim_text: str
    sentence_text: str = ""
    cited_references: List[str] = Field(default_factory=list)  # e.g. ["R1", "R2"]
    label: EntailmentLabel = EntailmentLabel.SUPPORTED
    confidence: float = 1.0
    evidence_snippets: List[str] = Field(default_factory=list)
    explanation: str = ""


class VerificationReport(BaseModel):
    claims: List[VerifiedClaim] = Field(default_factory=list)
    integrity_warnings: List[str] = Field(default_factory=list)
    conflict_flags: List[str] = Field(default_factory=list)
    faithfulness_score: float = 100.0  # percentage (0.0 - 100.0)
    total_claims: int = 0
    supported_claims: int = 0


# ---------------------------------------------------------------------------
# WriterAgent & Report Schemas
# ---------------------------------------------------------------------------


class ReportReference(BaseModel):
    label: str  # e.g., "R1", "R2"
    paper_id: str
    doi: Optional[str] = None
    title: str
    source: Optional[str] = None
    year: Optional[int] = None
    url: Optional[str] = None


class RelatedWorkDraft(BaseModel):
    markdown: str


class ResearchReport(BaseModel):
    id: str = Field(default_factory=lambda: f"REP-{uuid4().hex[:8].upper()}")
    question: str
    papers: List[Paper] = Field(default_factory=list)
    extractions: List[PaperExtraction] = Field(default_factory=list)
    synthesis: SynthesisOutput = Field(default_factory=SynthesisOutput)
    related_work_markdown: str = ""
    references: List[ReportReference] = Field(default_factory=list)
    verification: Optional[VerificationReport] = None
    warnings: List[str] = Field(default_factory=list)
    status: RunStatus = RunStatus.COMPLETED
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None


# Backward-compatible aliases
PipelineRunResult = ResearchReport
VerificationRunResponse = VerificationReport
VerificationClaimView = VerifiedClaim
