"""
Unit tests for Step 0: BibliographicChecker.
"""
import pytest
from app.modules.verification.schemas import ProcessContext, BibliographicCheckResult
from app.modules.verification.components.bibliographic_checker import BibliographicChecker
from app.modules.synthesis.schemas import NarrativeSentence


@pytest.fixture
def sample_process_context():
    return ProcessContext(
        process_id="proc_12345",
        paper_ref_map={
            "P1": "10.1038/s41586-020-2649-2",
            "P2": "10.1016/j.cell.2021.01.001"
        },
        doi_paper_map={
            "10.1038/s41586-020-2649-2": {"title": "AlphaFold Paper", "doi": "10.1038/s41586-020-2649-2"},
            "10.1016/j.cell.2021.01.001": {"title": "Cell Paper", "doi": "10.1016/j.cell.2021.01.001"}
        }
    )


def test_extract_citation_refs():
    checker = BibliographicChecker()
    text = "Model A outperforms previous benchmarks [P1] while Model B improves efficiency [P2]."
    refs = checker.extract_citation_refs(text)
    assert refs == ["P1", "P2"]


def test_valid_citation_resolves(sample_process_context):
    checker = BibliographicChecker()
    sentences = [
        NarrativeSentence(sentence_order=1, sentence_text="Model A achieved 94% accuracy [P1].", cited_paper_refs=["P1"]),
        NarrativeSentence(sentence_order=2, sentence_text="Model B achieved 92% accuracy [P2].", cited_paper_refs=["P2"]),
    ]
    valid_sentences, warnings = checker.check_integrity(sentences, sample_process_context)

    assert len(valid_sentences) == 2
    assert len(warnings) == 0


def test_unmapped_citation_triggers_warning(sample_process_context):
    checker = BibliographicChecker()
    sentences = [
        NarrativeSentence(sentence_order=1, sentence_text="Model A achieved 94% accuracy [P1].", cited_paper_refs=["P1"]),
        NarrativeSentence(sentence_order=2, sentence_text="Unknown model results [P99].", cited_paper_refs=["P99"]),
    ]
    valid_sentences, warnings = checker.check_integrity(sentences, sample_process_context)

    assert len(valid_sentences) == 1
    assert valid_sentences[0].cited_paper_refs == ["P1"]
    assert len(warnings) == 1
    assert warnings[0].p_id == "P99"
    assert warnings[0].process_id == "proc_12345"
    assert warnings[0].label == "INVALID_CITATION"
    assert warnings[0].reason == "id_not_found"
