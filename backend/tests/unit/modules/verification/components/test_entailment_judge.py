"""
Unit tests for Step 3: EntailmentJudge.
"""
import pytest
from app.modules.verification.schemas import AtomicClaim, EvidencePassage, StructuredEvidenceRef
from app.modules.verification.components.entailment_judge import EntailmentJudge


def test_entailment_judge_no_evidence():
    judge = EntailmentJudge()
    claim = AtomicClaim(claim_id="c1", process_id="proc_1", text="Sample claim", p_ids=["P1"])

    result = judge.judge_entailment(claim, passages=[], structured_evidence=None)

    assert result.claim_id == "c1"
    assert result.label == "UNSUPPORTED"
    assert result.confidence == 0.0


def test_entailment_judge_high_similarity_passage():
    judge = EntailmentJudge()
    claim = AtomicClaim(claim_id="c2", process_id="proc_1", text="AlphaFold predicts 3D protein structures accurately", p_ids=["P1"])
    passages = [
        EvidencePassage(sentence_id=1, text="AlphaFold predicts 3D protein structures accurately.", paper_doi="10.1038/s41586-020-2649-2", paper_id="P1", similarity_score=0.92)
    ]

    result = judge.judge_entailment(claim, passages=passages, structured_evidence=None)

    assert result.label == "SUPPORTED"
    assert result.confidence == 0.92
    assert result.primary_sentence_id == "1"


def test_entailment_judge_structured_evidence_match():
    judge = EntailmentJudge()
    claim = AtomicClaim(claim_id="c3", process_id="proc_1", text="Model achieves 94.2% accuracy on ImageNet", p_ids=["P1"])
    structured_ref = StructuredEvidenceRef(
        metric_name="Accuracy",
        dataset="ImageNet",
        comparable=True,
        value="94.2%",
        source_paper_doi="10.1016/j.cell.2021.01.001",
        source_paper_id="P1"
    )

    result = judge.judge_entailment(claim, passages=[], structured_evidence=structured_ref)

    assert result.label == "SUPPORTED"
    assert result.confidence == 0.95
