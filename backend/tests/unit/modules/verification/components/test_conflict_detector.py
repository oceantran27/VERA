"""
Unit tests for Step 4: ConflictDetector.
"""
import pytest
from app.modules.verification.schemas import AtomicClaim, EvidencePassage
from app.modules.verification.components.conflict_detector import ConflictDetector


def test_conflict_detector_single_paper_returns_none():
    detector = ConflictDetector()
    claim = AtomicClaim(claim_id="c1", process_id="proc_1", text="Single paper claim", p_ids=["P1"])
    passages = [
        EvidencePassage(sentence_id=1, text="Sample text", paper_doi="10.1000/1", paper_id="P1", similarity_score=0.8)
    ]

    result = detector.detect_conflicts(claim, passages)

    assert result is None


def test_conflict_detector_multi_paper_execution():
    detector = ConflictDetector()
    claim = AtomicClaim(claim_id="c2", process_id="proc_1", text="Multi-paper comparison claim", p_ids=["P1", "P2"])
    passages = [
        EvidencePassage(sentence_id=1, text="Paper P1 shows 95% accuracy.", paper_doi="10.1000/1", paper_id="P1", similarity_score=0.8),
        EvidencePassage(sentence_id=2, text="Paper P2 shows 60% accuracy under same conditions.", paper_doi="10.1000/2", paper_id="P2", similarity_score=0.75)
    ]

    result = detector.detect_conflicts(claim, passages)

    assert result is not None
    assert result.claim_id == "c2"
    assert 0 <= result.conflict_intensity <= 10
