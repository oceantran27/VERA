"""
Integration test for full Layer 3 Verification Pipeline execution.
"""
import pytest
from app.modules.verification.schemas import (
    ProcessContext,
    VerificationRunRequest,
    VerificationRunResponse
)
from app.modules.verification.service import VerificationService
from app.modules.synthesis.schemas import NarrativeSentence, SynthesisResponse, NarrativeSynthesis, PaperExtraction, ComparisonTable, ClusterComparisonTable, ComparisonSubGroup, ComparisonTableEntry


@pytest.fixture
def sample_verification_setup():
    process_id = "proc_e2e_999"
    paper_ref_map = {
        "P1": "10.1038/s41586-020-2649-2",
        "P2": "10.1016/j.cell.2021.01.001"
    }
    doi_paper_map = {
        "10.1038/s41586-020-2649-2": {
            "doi": "10.1038/s41586-020-2649-2",
            "title": "AlphaFold Paper",
            "abstract": "AlphaFold predicts 3D protein structures accurately. It achieved 92.4% GDT on CASP14 targets."
        },
        "10.1016/j.cell.2021.01.001": {
            "doi": "10.1016/j.cell.2021.01.001",
            "title": "ESM Paper",
            "abstract": "ESM language model predicts variant effects across benchmarks. It achieved strong perplexity scores."
        }
    }
    process_context = ProcessContext(
        process_id=process_id,
        paper_ref_map=paper_ref_map,
        doi_paper_map=doi_paper_map
    )

    narrative_sentences = [
        NarrativeSentence(sentence_order=1, sentence_text="AlphaFold predicts 3D protein structures accurately [P1].", cited_paper_refs=["P1"]),
        NarrativeSentence(sentence_order=2, sentence_text="ESM language model predicts variant effects [P2].", cited_paper_refs=["P2"]),
        NarrativeSentence(sentence_order=3, sentence_text="Unknown model citation [P99].", cited_paper_refs=["P99"])
    ]

    return process_context, narrative_sentences


@pytest.mark.anyio
async def test_run_verification_pipeline(sample_verification_setup):
    process_context, narrative_sentences = sample_verification_setup
    service = VerificationService()

    response: VerificationRunResponse = await service.run_verification(
        process_context=process_context,
        narrative_sentences=narrative_sentences
    )

    assert response.process_id == "proc_e2e_999"
    assert response.status == "COMPLETED_WITH_WARNINGS"
    assert len(response.integrity_warnings) == 1
    assert response.integrity_warnings[0].p_id == "P99"

    # 2 valid claims verified
    assert len(response.claims) == 2
    assert response.claims[0].label in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    assert response.claims[0].process_id == "proc_e2e_999"
    assert len(response.claims[0].explanation) > 0
