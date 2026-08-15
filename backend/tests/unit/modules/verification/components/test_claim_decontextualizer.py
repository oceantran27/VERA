"""
Unit tests for Step 1: ClaimDecontextualizer.
"""
import pytest
from app.modules.verification.schemas import ProcessContext
from app.modules.verification.components.claim_segmenter import ClaimDecontextualizer
from app.modules.synthesis.schemas import NarrativeSentence


@pytest.fixture
def sample_process_context():
    return ProcessContext(
        process_id="proc_56789",
        paper_ref_map={"P1": "10.1038/s41586-020-2649-2"},
        doi_paper_map={"10.1038/s41586-020-2649-2": {"title": "AlphaFold Paper"}}
    )


def test_claim_decontextualizer_fallback(sample_process_context):
    decontextualizer = ClaimDecontextualizer()
    sentences = [
        NarrativeSentence(sentence_order=1, sentence_text="AlphaFold achieves 94% accuracy on CASP14 benchmark [P1].", cited_paper_refs=["P1"]),
        NarrativeSentence(sentence_order=2, sentence_text="Future work might suggest further improvements [P1].", cited_paper_refs=["P1"])
    ]

    claims = decontextualizer.decontextualize(sentences, sample_process_context)

    # Speculative sentence should be filtered out
    assert len(claims) == 1
    assert claims[0].process_id == "proc_56789"
    assert "AlphaFold achieves 94% accuracy" in claims[0].text
    assert claims[0].p_ids == ["P1"]


def test_speculative_filtering():
    decontextualizer = ClaimDecontextualizer()
    assert decontextualizer.is_speculative("Future work might suggest better results") is True
    assert decontextualizer.is_speculative("The model achieved 95% accuracy on ImageNet") is False
