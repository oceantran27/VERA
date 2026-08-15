"""
Unit tests for Step 5: Explanation & Exposure Builder (ExplanationBuilder).
"""
from app.modules.verification.components.explanation_generator import ExplanationBuilder
from app.modules.verification.schemas import (
    AtomicClaim,
    EntailmentResult,
    EvidencePassage,
    StructuredEvidenceRef,
    ConflictFlag
)


def test_build_claim_view_assembly():
    """Verify build_claim_view assembles a complete VerificationClaimView object."""
    builder = ExplanationBuilder(llm_client=None)

    claim = AtomicClaim(
        claim_id="claim_1",
        process_id="proc_123",
        text="AlphaFold predicts 3D protein structure with high accuracy.",
        p_ids=["P1"],
        original_sentence="AlphaFold predicts 3D protein structure [P1]."
    )

    entailment = EntailmentResult(
        claim_id="claim_1",
        label="SUPPORTED",
        confidence=0.95,
        primary_sentence_id="0",
        judge_path="nli_gate"
    )

    passages = [
        EvidencePassage(
            paper_id="P1",
            paper_doi="10.1038/s41586-021-03819-2",
            sentence_id=0,
            text="AlphaFold achieves high accuracy on CASP14 targets.",
            similarity_score=0.88
        )
    ]

    claim_view = builder.build_claim_view(
        claim=claim,
        entailment=entailment,
        passages=passages
    )

    assert claim_view.claim_id == "claim_1"
    assert claim_view.process_id == "proc_123"
    assert claim_view.label == "SUPPORTED"
    assert claim_view.confidence == 0.95
    assert len(claim_view.evidence_passages) == 1
    assert "Paper P1" in claim_view.explanation or "supported" in claim_view.explanation.lower()


def test_generate_explanation_fallback_rules():
    """Verify rule-based explanation generation fallbacks for different labels."""
    builder = ExplanationBuilder(llm_client=None)

    claim = AtomicClaim(
        claim_id="c1",
        process_id="proc_1",
        text="Sample claim",
        p_ids=["P1", "P2"]
    )

    # 1. SUPPORTED fallback
    ent_supp = EntailmentResult(claim_id="c1", label="SUPPORTED", confidence=0.9)
    exp_supp = builder.generate_explanation(claim, ent_supp, passages=[])
    assert "supported" in exp_supp.lower()

    # 2. PARTIALLY_SUPPORTED fallback
    ent_part = EntailmentResult(claim_id="c1", label="PARTIALLY_SUPPORTED", confidence=0.6)
    exp_part = builder.generate_explanation(claim, ent_part, passages=[])
    assert "partially supported" in exp_part.lower()

    # 3. CONFLICTING fallback
    conflict = ConflictFlag(claim_id="c1", conflict_intensity=7, conflict_description="Direct disagreement on ImageNet.")
    ent_conf = EntailmentResult(claim_id="c1", label="CONFLICTING", confidence=0.8)
    exp_conf = builder.generate_explanation(claim, ent_conf, passages=[], conflict_flag=conflict)
    assert "conflicting" in exp_conf.lower() or "disagreement" in exp_conf.lower()

    # 4. UNSUPPORTED fallback
    ent_unsup = EntailmentResult(claim_id="c1", label="UNSUPPORTED", confidence=0.1)
    exp_unsup = builder.generate_explanation(claim, ent_unsup, passages=[])
    assert "insufficient" in exp_unsup.lower()
