"""Pydantic models of the evaluation: the parsed Markdown report and the structural and full citation scores.
"""
from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field

from app.utils.sentence_tokenizer import ParsedSentence


class ParsedReferenceEntry(BaseModel):
    label: str
    raw_text: str
    extracted_title: Optional[str] = None
    extracted_url: Optional[str] = None
    extracted_year: Optional[int] = None
    matched_paper_id: Optional[str] = None
    is_metadata_valid: bool = False
    metadata_match_score: float = 0.0


class ParsedMarkdownReport(BaseModel):
    body_text: str
    sentences: list[ParsedSentence] = Field(default_factory=list)
    body_citation_labels: list[str] = Field(default_factory=list)
    unique_body_citations: list[str] = Field(default_factory=list)
    reference_entries: list[ParsedReferenceEntry] = Field(default_factory=list)
    raw_references_text: str = ""
    has_references_section: bool = False


class StructuralIntegrityScores(BaseModel):
    valid_citation_ratio: float
    bibliography_coverage: float
    phantom_citation_rate: float
    reference_section_parity: bool
    total_body_citations: int
    valid_body_citations: int
    cited_paper_count: int
    available_paper_count: int
    parity_details: dict[str, Any] = Field(default_factory=dict)


class FullCitationEvaluationReport(BaseModel):
    """Báo cáo đánh giá toàn vẹn cấu trúc và tổng hợp đa nguồn cho 1 ResearchReport."""
    report_id: str
    question: str
    structural_scores: StructuralIntegrityScores
    synthesis_metrics: dict[str, Optional[float]] = Field(default_factory=dict)
