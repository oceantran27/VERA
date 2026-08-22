"""
Unit tests for Layer 3 Verification module (Steps 0-5).
"""
import asyncio
from vera.schemas import (
    AtomicClaim,
    EvidencePassage,
    NarrativeSentence,
    ProcessContext,
)
from vera.verification import (
    BibliographicChecker,
    ClaimDecontextualizer,
    ConflictDetector,
    EntailmentJudge,
    EvidenceRetriever,
    ExplanationGenerator,
    VerificationService,
)


def test_bibliographic_checker_step_0():
    checker = BibliographicChecker()
    context = ProcessContext(
        process_id="TEST-1",
        p_id_to_doi_map={"P1": "10.1038/s41586-021-03819-2"},
        retracted_dois=["10.1038/s41586-021-03819-2"],
    )
    sentences = [
        NarrativeSentence(sentence_id="S1", section_title="Sec", text="AlphaFold predicts structure [P1]."),
        NarrativeSentence(sentence_id="S2", section_title="Sec", text="Hallucinated model [P99]."),
    ]

    valid, warnings = checker.check_integrity(sentences, context)
    assert len(valid) == 1
    assert valid[0].sentence_id == "S1"
    assert len(warnings) == 2


def test_claim_decontextualizer_step_1(mock_llm):
    decontextualizer = ClaimDecontextualizer(llm_client=mock_llm)
    context = ProcessContext(process_id="TEST-1", p_id_to_doi_map={"P1": "10.1000/1"})
    sentences = [
        NarrativeSentence(sentence_id="S1", section_title="Sec", text="AlphaFold achieves 92.4% on CASP14 [P1].")
    ]
    claims = decontextualizer.decontextualize(sentences, context)
    assert len(claims) >= 1
    assert "CASP14" in claims[0].text


def test_evidence_retriever_step_2(mock_embeddings):
    retriever = EvidenceRetriever(embedding_client=mock_embeddings)
    context = ProcessContext(
        process_id="TEST-1",
        p_id_to_doi_map={"P1": "10.1000/1"},
        doi_to_paper_map={"10.1000/1": {"abstract": "AlphaFold achieves high accuracy. CASP14 benchmark results show 92.4%."}},
    )
    claim = AtomicClaim(claim_id="C1", text="AlphaFold CASP14 accuracy is 92.4%.", p_ids=["P1"])
    passages, struct_ref = retriever.retrieve_evidence(claim, context)
    assert len(passages) >= 1


def test_entailment_judge_step_3(mock_llm):
    judge = EntailmentJudge(llm_client=mock_llm)
    claim = AtomicClaim(claim_id="C1", text="AlphaFold achieves 92.4% on CASP14.", p_ids=["P1"])
    passages = [EvidencePassage(sentence_id="S1", text="CASP14 accuracy is 92.4%.", paper_doi="10.1000/1", score=0.9)]
    verdict = judge.judge_entailment(claim, passages)
    assert verdict.label in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"]


def test_verification_service_full_run(mock_llm, mock_embeddings):
    service = VerificationService(llm_client=mock_llm, embedding_client=mock_embeddings)
    context = ProcessContext(
        process_id="TEST-RUN",
        p_id_to_doi_map={"P1": "10.1038/s41586-021-03819-2"},
        doi_to_paper_map={"10.1038/s41586-021-03819-2": {"abstract": "AlphaFold achieves 92.4% on CASP14."}},
    )
    sentences = [
        NarrativeSentence(sentence_id="S1", section_title="Sec", text="AlphaFold achieves 92.4% on CASP14 [P1].")
    ]
    res = asyncio.run(service.run(process_context=context, narrative_sentences=sentences))
    assert res.status == "COMPLETED"
    assert len(res.claims) >= 1
