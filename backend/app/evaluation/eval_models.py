from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ParsedSentence(BaseModel):
    sentence_id: int
    text: str
    clean_text: str
    citation_labels: list[str] = Field(default_factory=list)
    start_char: int = 0
    end_char: int = 0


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


VerdictType = Literal["SUPPORTS", "CONTRADICTS", "NEUTRAL"]


class SingleCitationAttribution(BaseModel):
    """Kết quả kiểm chứng cho 1 nhãn trích dẫn đính kèm 1 câu luận điểm."""
    citation_label: str
    paper_id: Optional[str] = None
    paper_title: str
    premise_text: str = ""
    verdict: VerdictType
    confidence: float
    cot_reasoning: str
    evidence_snippet: str


class SentenceAttributionEval(BaseModel):
    """Kết quả kiểm chứng toàn bộ các trích dẫn của 1 câu văn."""
    sentence_id: int
    raw_text: str
    clean_hypothesis: str
    citation_labels: list[str]
    has_valid_support: bool  # True nếu có ít nhất 1 citation SUPPORTS (CR contribution = 1.0)
    sentence_precision: float  # Số citation SUPPORTS / Tổng số citation trong câu (CP contribution, e.g. 1/3)
    attributions: list[SingleCitationAttribution] = Field(default_factory=list)


class SemanticReliabilityScores(BaseModel):
    """Bộ chỉ số đánh giá độ tin cậy ngữ nghĩa (Tầng 2)."""
    citation_precision: float  # CP (Tổng SUPPORTS attributions / Tổng attributions)
    citation_recall: float  # CR (Số câu có has_valid_support=True / Tổng số câu)
    total_claims_evaluated: int  # Tổng số câu được đánh giá
    supported_claims_count: int  # Số câu đạt has_valid_support = True
    total_attributions_evaluated: int  # Tổng số cặp (Câu, Nhãn cite)
    supported_attributions_count: int  # Số cặp đạt SUPPORTS
    contradicted_attributions_count: int  # Số cặp đạt CONTRADICTS
    neutral_attributions_count: int  # Số cặp đạt NEUTRAL


class FullCitationEvaluationReport(BaseModel):
    """Báo cáo đánh giá tổng hợp cả 2 Tầng cho 1 ResearchReport."""
    report_id: str
    question: str
    evaluator_model: str = "gpt-4.1-mini"
    structural_scores: StructuralIntegrityScores
    semantic_scores: SemanticReliabilityScores
    sentence_evaluations: list[SentenceAttributionEval] = Field(default_factory=list)
