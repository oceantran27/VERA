"""
DTO Schemas for Layer 3: Verification endpoints and pipeline components.
"""
from typing import List, Dict, Any, Optional, Tuple, Literal
from pydantic import BaseModel, Field


class ProcessContext(BaseModel):
    """
    Python logic layer domain representation for a full pipeline run execution.
    Composite key (process_id, paper_id) is unique across system data.
    """
    process_id: str = Field(..., description="Unique process run identifier (PK)")
    paper_ref_map: Dict[str, str] = Field(default_factory=dict, description="Map of paper_id (P1, P2...) to canonical DOI")
    doi_paper_map: Dict[str, Any] = Field(default_factory=dict, description="Map of canonical DOI to PaperModel")

    def get_doi_for_ref(self, paper_id: str) -> Optional[str]:
        """Resolves (process_id, paper_id) -> canonical DOI."""
        return self.paper_ref_map.get(paper_id)

    def get_paper_by_ref(self, paper_id: str) -> Optional[Any]:
        """Resolves paper_id directly to canonical PaperModel or dict."""
        doi = self.get_doi_for_ref(paper_id)
        return self.doi_paper_map.get(doi) if doi else None


class BibliographicCheckResult(BaseModel):
    """Output of Step 0: Bibliographic Integrity Check."""
    claim_span_id: str = Field(..., description="Identifier for narrative sentence/span")
    p_id: str = Field(..., description="Local paper_id cited within process (e.g. 'P1')")
    process_id: str = Field(..., description="Parent process_id identifier")
    doi: Optional[str] = Field(None, description="Resolved canonical paper DOI")
    label: Literal["VALID_CITATION", "INVALID_CITATION"] = Field(..., description="Citation integrity label")
    reason: Optional[str] = Field(None, description="Failure explanation (e.g. 'id_not_found')")


class AtomicClaim(BaseModel):
    """Output of Step 1: Claim Segmentation & Decontextualization."""
    claim_id: str = Field(..., description="Unique atomic claim identifier")
    process_id: str = Field(..., description="Parent process_id identifier")
    text: str = Field(..., description="Decontextualized self-contained claim text")
    p_ids: List[str] = Field(default_factory=list, description="Cited paper_ids in process (e.g. ['P1', 'P2'])")
    source_span_offset: Tuple[int, int] = Field((0, 0), description="Character start/end offset in original narrative")
    original_sentence: str = Field("", description="Raw narrative sentence text")


class EvidencePassage(BaseModel):
    """Output of Step 2: Abstract Sentence Evidence."""
    sentence_id: int = Field(..., description="0-indexed sentence position in abstract")
    text: str = Field(..., description="Abstract sentence content")
    paper_doi: str = Field(..., description="Canonical paper DOI")
    paper_id: str = Field(..., description="Local paper_id in process (e.g. 'P1')")
    similarity_score: float = Field(0.0, description="BGE v1.5 Cosine similarity score to claim")


class StructuredEvidenceRef(BaseModel):
    """Output of Step 2: Layer 2 Phase C Comparison Table Evidence."""
    metric_name: str = Field(..., description="Extracted metric name")
    dataset: Optional[str] = Field(None, description="Dataset name if applicable")
    comparable: bool = Field(False, description="True if sub-group contains >= 2 papers")
    value: str = Field(..., description="Extracted value string")
    source_paper_doi: str = Field(..., description="Canonical paper DOI")
    source_paper_id: str = Field(..., description="Local paper_id in process (e.g. 'P1')")


class EntailmentResult(BaseModel):
    """Output of Step 3: Entailment Judge."""
    claim_id: str = Field(..., description="Unique claim identifier")
    label: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"] = Field("UNSUPPORTED")
    confidence: float = Field(0.0, description="Entailment confidence score")
    primary_sentence_id: Optional[str] = Field(None, description="Primary supporting sentence ID")
    judge_path: Literal["nli_gate", "llm_judge"] = Field("nli_gate", description="Path taken for judgment")


class ConflictFlag(BaseModel):
    """Output of Step 4: Cross-Paper Conflict Detector."""
    claim_id: str = Field(..., description="Unique claim identifier")
    conflict_intensity: int = Field(0, description="0-10 Likert intensity scale")
    conflict_description: Optional[str] = Field(None, description="Human-readable conflict description")


class VerificationClaimView(BaseModel):
    """Final Step 5 payload per claim for UI exposure."""
    claim_id: str = Field(..., description="Unique claim identifier")
    process_id: str = Field(..., description="Parent process_id identifier")
    claim_text: str = Field(..., description="Decontextualized claim text")
    label: str = Field(..., description="Verification verdict label")
    confidence: float = Field(0.0, description="Verdict confidence score")
    evidence_passages: List[EvidencePassage] = Field(default_factory=list)
    structured_evidence: Optional[StructuredEvidenceRef] = None
    explanation: str = Field("", description="Evidence-constrained summary explanation")
    conflict_flag: Optional[ConflictFlag] = None


class VerificationRunRequest(BaseModel):
    """API Request DTO for /api/v1/verification-runs."""
    process_id: str = Field(..., description="Process run identifier")
    synthesis_run_id: Optional[str] = None
    synthesis_response: Optional[Any] = None  # SynthesisResponse payload
    papers: List[Any] = Field(default_factory=list, description="List of paper objects")
    narrative_text: Optional[str] = Field(None, description="Optional raw narrative text input")
    paper_ref_map: Dict[str, str] = Field(default_factory=dict, description="Optional map of P_id to canonical DOI")
    doi_paper_map: Dict[str, Any] = Field(default_factory=dict, description="Optional map of canonical DOI to Paper object")
    narrative_sentences: List[Any] = Field(default_factory=list, description="Optional list of narrative sentence objects or strings")


class VerificationRunResponse(BaseModel):
    """API Response DTO for /api/v1/verification-runs."""
    process_id: str = Field(..., description="Process run identifier")
    status: Literal["COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"] = "COMPLETED"
    claims: List[VerificationClaimView] = Field(default_factory=list)
    integrity_warnings: List[BibliographicCheckResult] = Field(default_factory=list)
    warning_data: Optional[Dict[str, Any]] = None


# Phase Testing DTO Schemas (/api/v1/verification/test/stepX-...)

class PhaseStep0Request(BaseModel):
    process_id: str = Field("proc_test", description="Process run identifier")
    narrative_sentences: List[Any] = Field(default_factory=list, description="Narrative sentences to check")
    narrative_text: Optional[str] = Field(None, description="Optional raw narrative text string")
    paper_ref_map: Dict[str, str] = Field(default_factory=dict, description="P_id to DOI mapping")


class PhaseStep0Response(BaseModel):
    valid_sentences: List[Any] = Field(default_factory=list)
    integrity_warnings: List[BibliographicCheckResult] = Field(default_factory=list)


class PhaseStep1Request(BaseModel):
    process_id: str = Field("proc_test", description="Process run identifier")
    valid_sentences: List[Any] = Field(default_factory=list)
    narrative_text: Optional[str] = Field(None, description="Optional raw narrative text")
    paper_ref_map: Dict[str, str] = Field(default_factory=dict)


class PhaseStep1Response(BaseModel):
    atomic_claims: List[AtomicClaim] = Field(default_factory=list)


class PhaseStep2Request(BaseModel):
    process_id: str = Field("proc_test", description="Process run identifier")
    claim: AtomicClaim
    paper_ref_map: Dict[str, str] = Field(default_factory=dict)
    doi_paper_map: Dict[str, Any] = Field(default_factory=dict)
    section_relink_map: Optional[Any] = None
    comparison_table: Optional[Any] = None
    top_k: int = Field(3, description="Sentences per paper limit")


class PhaseStep2Response(BaseModel):
    passages: List[EvidencePassage] = Field(default_factory=list)
    structured_evidence: Optional[StructuredEvidenceRef] = None


class PhaseStep3Request(BaseModel):
    claim: AtomicClaim
    passages: List[EvidencePassage] = Field(default_factory=list)
    structured_evidence: Optional[StructuredEvidenceRef] = None


class PhaseStep3Response(BaseModel):
    entailment: EntailmentResult


class PhaseStep4Request(BaseModel):
    claim: AtomicClaim
    passages: List[EvidencePassage] = Field(default_factory=list)


class PhaseStep4Response(BaseModel):
    conflict_flag: Optional[ConflictFlag] = None


class PhaseStep5Request(BaseModel):
    claim: AtomicClaim
    entailment: EntailmentResult
    passages: List[EvidencePassage] = Field(default_factory=list)
    structured_evidence: Optional[StructuredEvidenceRef] = None
    conflict_flag: Optional[ConflictFlag] = None


class PhaseStep5Response(BaseModel):
    claim_view: VerificationClaimView


# Backward compatibility aliases
VerificationRequest = VerificationRunRequest
VerificationResponse = VerificationRunResponse



