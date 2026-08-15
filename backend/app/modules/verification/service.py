"""
Service Orchestrator for Layer 3: Verification.
Chains Step 0 through Step 5 (Bibliographic, Segment/Decontextualize, Retrieve, Entailment, Conflict, Explanation).
"""
import logging
from typing import Dict, Any, List, Optional

from app.modules.verification.schemas import (
    ProcessContext,
    VerificationRunRequest,
    VerificationRunResponse,
    VerificationClaimView,
    BibliographicCheckResult
)
from app.modules.verification.components.bibliographic_checker import BibliographicChecker
from app.modules.verification.components.claim_segmenter import ClaimDecontextualizer
from app.modules.verification.components.evidence_retriever import EvidenceRetriever
from app.modules.verification.components.entailment_judge import EntailmentJudge
from app.modules.verification.components.conflict_detector import ConflictDetector
from app.modules.verification.components.explanation_generator import ExplanationBuilder
from app.infrastructure.llm.llm_client import LLMClient
from app.infrastructure.vector_store.embedding_client import EmbeddingClient

logger = logging.getLogger(__name__)


class VerificationService:
    """
    Coordinates Layer 3 verification steps from Step 0 to Step 5.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None
    ):
        self.llm_client = llm_client
        self.embedding_client = embedding_client
        self.bibliographic_checker = BibliographicChecker()
        self.claim_decontextualizer = ClaimDecontextualizer(llm_client=llm_client)
        self.evidence_retriever = EvidenceRetriever(embedding_client=embedding_client)
        self.entailment_judge = EntailmentJudge(llm_client=llm_client)
        self.conflict_detector = ConflictDetector(llm_client=llm_client)
        self.explanation_builder = ExplanationBuilder(llm_client=llm_client)

    async def run_verification(
        self,
        process_context: ProcessContext,
        narrative_sentences: List[Any],
        section_relink_map: Optional[Any] = None,
        comparison_table: Optional[Any] = None
    ) -> VerificationRunResponse:
        """
        Executes the full Layer 3 verification pipeline.
        """
        # Step 0: Bibliographic Integrity Check (0 LLM call)
        valid_sentences, integrity_warnings = self.bibliographic_checker.check_integrity(
            narrative_sentences=narrative_sentences,
            process_context=process_context
        )

        # Step 1: Claim Segmentation & Decontextualization
        atomic_claims = self.claim_decontextualizer.decontextualize(
            valid_sentences=valid_sentences,
            process_context=process_context
        )

        claim_views: List[VerificationClaimView] = []

        for claim in atomic_claims:
            # Step 2: Scoped Evidence Retrieval (Top-3 sentences & comparison table)
            passages, structured_ref = self.evidence_retriever.retrieve_evidence(
                claim=claim,
                process_context=process_context,
                section_relink_map=section_relink_map,
                comparison_table=comparison_table,
                top_k=3
            )

            # Step 3: Warranted-Entailment Judging
            entailment = self.entailment_judge.judge_entailment(
                claim=claim,
                passages=passages,
                structured_evidence=structured_ref
            )

            # Step 4: Cross-Paper Conflict Detection (if cited >= 2 papers)
            conflict_flag = self.conflict_detector.detect_conflicts(
                claim=claim,
                passages=passages
            )

            # Step 5: Explanation & Exposure Building
            claim_view = self.explanation_builder.build_claim_view(
                claim=claim,
                entailment=entailment,
                passages=passages,
                structured_evidence=structured_ref,
                conflict_flag=conflict_flag
            )
            claim_views.append(claim_view)

        status = "COMPLETED_WITH_WARNINGS" if integrity_warnings else "COMPLETED"

        return VerificationRunResponse(
            process_id=process_context.process_id,
            status=status,
            claims=claim_views,
            integrity_warnings=integrity_warnings
        )

    # ---------------------------------------------------------------------------
    # Phase Isolation Testing Methods
    # ---------------------------------------------------------------------------

    def test_step0_bibliographic(
        self,
        narrative_sentences: List[Any],
        process_context: ProcessContext
    ):
        """[Phase Test] Step 0: Bibliographic Integrity Checker."""
        return self.bibliographic_checker.check_integrity(
            narrative_sentences=narrative_sentences,
            process_context=process_context
        )

    def test_step1_decontextualize(
        self,
        valid_sentences: List[Any],
        process_context: ProcessContext
    ):
        """[Phase Test] Step 1: Claim Decontextualizer & Segmenter."""
        return self.claim_decontextualizer.decontextualize(
            valid_sentences=valid_sentences,
            process_context=process_context
        )

    def test_step2_retrieve_evidence(
        self,
        claim: Any,
        process_context: ProcessContext,
        section_relink_map: Optional[Any] = None,
        comparison_table: Optional[Any] = None,
        top_k: int = 3
    ):
        """[Phase Test] Step 2: Scoped Evidence Retriever."""
        return self.evidence_retriever.retrieve_evidence(
            claim=claim,
            process_context=process_context,
            section_relink_map=section_relink_map,
            comparison_table=comparison_table,
            top_k=top_k
        )

    def test_step3_entailment_judge(
        self,
        claim: Any,
        passages: List[Any],
        structured_evidence: Optional[Any] = None
    ):
        """[Phase Test] Step 3: Warranted-Entailment Judge."""
        return self.entailment_judge.judge_entailment(
            claim=claim,
            passages=passages,
            structured_evidence=structured_evidence
        )

    def test_step4_conflict_detector(
        self,
        claim: Any,
        passages: List[Any]
    ):
        """[Phase Test] Step 4: Cross-Paper Conflict Detector."""
        return self.conflict_detector.detect_conflicts(
            claim=claim,
            passages=passages
        )

    def test_step5_explanation_builder(
        self,
        claim: Any,
        entailment: Any,
        passages: List[Any],
        structured_evidence: Optional[Any] = None,
        conflict_flag: Optional[Any] = None
    ):
        """[Phase Test] Step 5: Explanation & View Builder."""
        return self.explanation_builder.build_claim_view(
            claim=claim,
            entailment=entailment,
            passages=passages,
            structured_evidence=structured_evidence,
            conflict_flag=conflict_flag
        )


# Alias for backward compatibility
VerificationOrchestrator = VerificationService


