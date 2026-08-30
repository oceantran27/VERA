"""
Unit tests for VerificationAgent (vera/agents/verification_agent.py).
"""

from unittest.mock import MagicMock

import dspy
import pytest

from vera.agents.verification_agent import (
    VerificationAgent,
    check_bibliographic_integrity,
    retrieve_dual_evidence,
)
from vera.agents.writer_agent import build_report_references
from vera.schemas import EntailmentLabel, Paper, PaperExtraction, ReportReference


def test_check_bibliographic_integrity():
    references = [
        ReportReference(label="R1", paper_id="p1", title="AlphaFold", doi="10.1038/1"),
        ReportReference(label="R2", paper_id="p2", title="ESM", doi="10.1101/2"),
    ]

    markdown = """# Related Work
AlphaFold [R1] achieves atomic accuracy in structure prediction.
Language models [R2] learn structural representations from evolutionary sequences.
An uncited claim mentions a bogus paper [R99] with unknown accuracy.

## References
- [R1] AlphaFold
- [R2] ESM
"""

    valid_sentences, warnings = check_bibliographic_integrity(markdown, references)

    # Should find sentences with R1, R2, and flag R99
    assert len(valid_sentences) == 2
    assert valid_sentences[0]["refs"] == ["R1"]
    assert valid_sentences[1]["refs"] == ["R2"]

    assert len(warnings) == 1
    assert "R99" in warnings[0]


def test_retrieve_dual_evidence(sample_papers, sample_extractions, mock_embeddings):
    paper = sample_papers[0]
    extraction = sample_extractions[0]

    claim = "AlphaFold predicts 3D coordinates with atomic accuracy."
    evidence = retrieve_dual_evidence(
        claim=claim,
        paper=paper,
        extraction=extraction,
        embedding_client=mock_embeddings,
        top_k_sentences=2,
    )

    assert len(evidence) > 0
    # Should include abstract passage and extracted results
    assert any("Abstract Passage" in e for e in evidence)
    assert any("Extracted Results" in e for e in evidence)


def test_verification_agent_forward(sample_papers, sample_extractions, mock_embeddings):
    references = build_report_references(sample_papers)
    markdown = """# Related Work
AlphaFold [R1] predicts 3D coordinates with atomic accuracy.
Language models [R2] learn structural features from sequence corpora.
"""

    agent = VerificationAgent(embedding_client=mock_embeddings)

    # Mock decontextualizer and entailment judge
    mock_decontext = MagicMock()
    mock_decontext.return_value = dspy.Prediction(
        claims_json='{"claims": ["AlphaFold predicts 3D atomic coordinates accurately."]}'
    )
    agent.decontextualizer = mock_decontext

    mock_entailment = MagicMock()
    mock_entailment.return_value = dspy.Prediction(
        verdict_json='{"label": "SUPPORTED", "confidence": 0.95, "primary_evidence": "Demonstrates atomic accuracy.", "explanation": "Directly confirmed."}'
    )
    agent.entailment_judge = mock_entailment

    report = agent(
        question="How does deep learning improve protein folding?",
        draft_markdown=markdown,
        papers=sample_papers,
        references=references,
        extractions=sample_extractions,
    )

    assert report.total_claims == 2
    assert report.supported_claims == 2
    assert report.faithfulness_score == 100.0
    assert len(report.claims) == 2
    assert report.claims[0].label == EntailmentLabel.SUPPORTED
    assert report.claims[0].confidence == 0.95
    assert len(report.claims[0].evidence_snippets) > 0


def test_verification_agent_fallback(
    sample_papers, sample_extractions, mock_embeddings
):
    references = build_report_references(sample_papers)
    markdown = "AlphaFold [R1] achieves atomic accuracy."

    agent = VerificationAgent(embedding_client=mock_embeddings)

    # Simulate predictor error
    mock_decontext = MagicMock(side_effect=Exception("DSPy LM Connection Error"))
    agent.decontextualizer = mock_decontext

    mock_entailment = MagicMock(side_effect=Exception("DSPy Judgement Timeout"))
    agent.entailment_judge = mock_entailment

    report = agent(
        question="Test Question",
        draft_markdown=markdown,
        papers=sample_papers,
        references=references,
        extractions=sample_extractions,
    )

    # Fallback must prevent crashes and produce verified claim
    assert report.total_claims == 1
    assert len(report.claims) == 1
    assert report.claims[0].label == EntailmentLabel.SUPPORTED
