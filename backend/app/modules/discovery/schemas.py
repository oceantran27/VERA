"""
Layer 1 discovery DTOs.

This module owns the public API contract for the Paper Discovery Agent:
- create a discovery run
- retrieve a discovery run
- retrieve a stored paper by DOI

It does not own business logic, persistence, or arXiv integration.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class DiscoveryRunStatus(str, Enum):
    """Lifecycle states for a discovery run snapshot."""

    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    FAILED = "FAILED"


class QueryRetrievalStatus(str, Enum):
    """Lifecycle states for one generated query."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    COMPLETED_EMPTY = "COMPLETED_EMPTY"
    FAILED = "FAILED"


class RetrievalMode(str, Enum):
    """Supported retrieval modes for Layer 1 v1."""

    ARXIV_API = "ARXIV_API"


class FullTextStatus(str, Enum):
    """Full-text availability indicators returned by Layer 1."""

    ARXIV_PDF_AVAILABLE = "ARXIV_PDF_AVAILABLE"
    PDF_URL_MISSING = "PDF_URL_MISSING"


class ScoreInputBasis(str, Enum):
    """What fields were used to compute the relevance score."""

    TITLE_AND_ABSTRACT = "TITLE_AND_ABSTRACT"
    TITLE_ONLY = "TITLE_ONLY"


class DiscoveryRunOptions(BaseModel):
    """Optional request settings that remain intentionally small in v1."""

    max_papers: Optional[int] = Field(default=None, gt=0)


class DiscoveryRunCreateRequest(BaseModel):
    """Request body for POST /api/v1/discovery-runs."""

    research_question: str
    options: Optional[DiscoveryRunOptions] = None


class DiscoveryQueryResponse(BaseModel):
    """Serialized query metadata attached to a discovery run response."""

    query_id: str
    query_text: str
    retrieval_status: QueryRetrievalStatus
    retrieved_count: int


class DiscoveryWarningResponse(BaseModel):
    """Client-safe warning emitted by the discovery workflow."""

    code: str
    query_id: Optional[str] = None
    message: str


class DiscoveryErrorResponse(BaseModel):
    """Client-safe error object returned by the discovery API."""

    code: str
    message: str
    details: Optional[dict] = None
    request_id: Optional[str] = None


class DiscoveryPaperResponse(BaseModel):
    """Ranked paper item returned by the discovery API."""

    doi: str
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    published_date: Optional[str] = None
    updated_date: Optional[str] = None
    primary_category: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    pdf_url: Optional[str] = None
    entry_url: Optional[str] = None
    full_text_status: FullTextStatus
    relevance_score: float
    score_input_basis: ScoreInputBasis
    matched_query_ids: List[str] = Field(default_factory=list)
    retrieval_modes: List[RetrievalMode] = Field(default_factory=list)


class DiscoveryRunResponse(BaseModel):
    """Serialized discovery run returned by POST and GET endpoints."""

    discovery_run_id: str
    status: DiscoveryRunStatus
    research_question: str
    queries: List[DiscoveryQueryResponse] = Field(default_factory=list)
    papers: List[DiscoveryPaperResponse] = Field(default_factory=list)
    total_papers: int = 0
    warnings: List[DiscoveryWarningResponse] = Field(default_factory=list)
    error: Optional[DiscoveryErrorResponse] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class StoredPaperResponse(BaseModel):
    """Lookup response for GET /api/v1/papers?doi=..."""

    doi: str
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    published_date: Optional[str] = None
    updated_date: Optional[str] = None
    primary_category: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    pdf_url: Optional[str] = None
    entry_url: Optional[str] = None
    full_text_status: FullTextStatus
    source: str
