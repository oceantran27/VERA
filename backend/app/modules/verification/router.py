"""
Router for Layer 3: Verification.
Exposes endpoints to run claim verification pipelines.
"""
from fastapi import APIRouter, HTTPException, Depends, status
from app.modules.verification.schemas import (
    VerificationRunRequest,
    VerificationRunResponse,
    ProcessContext,
    PhaseStep0Request,
    PhaseStep0Response,
    PhaseStep1Request,
    PhaseStep1Response,
    PhaseStep2Request,
    PhaseStep2Response,
    PhaseStep3Request,
    PhaseStep3Response,
    PhaseStep4Request,
    PhaseStep4Response,
    PhaseStep5Request,
    PhaseStep5Response
)
from app.config import settings
from app.infrastructure.llm.llm_client import LLMClient
from app.infrastructure.vector_store.embedding_client import EmbeddingClient
from app.modules.verification.service import VerificationService

router = APIRouter(prefix="/verification", tags=["verification"])


def get_verification_service() -> VerificationService:
    """Dependency provider for VerificationService with gpt-4o-mini LLM client."""
    llm_client = LLMClient(default_model=settings.VERIFICATION_LLM_MODEL)
    embedding_client = EmbeddingClient()
    return VerificationService(
        llm_client=llm_client,
        embedding_client=embedding_client
    )


@router.post("/runs", response_model=VerificationRunResponse)
@router.post("/verification-runs", response_model=VerificationRunResponse)
async def create_verification_run(
    request: VerificationRunRequest,
    service: VerificationService = Depends(get_verification_service)
):
    """
    Run claim verification pipeline for a given process_id and synthesis payload.
    """
    if not request.process_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="process_id is required"
        )

    # Reconstruct ProcessContext and narrative sentences from request
    paper_ref_map = {}
    doi_paper_map = {}
    narrative_sentences = []
    section_relink_map = None
    comparison_table = None

    if request.synthesis_response:
        synth = request.synthesis_response
        if hasattr(synth, "narrative") and synth.narrative:
            narrative_sentences = getattr(synth.narrative, "sentences", [])
        elif isinstance(synth, dict) and "narrative" in synth:
            narrative_sentences = synth["narrative"].get("sentences", [])

        if hasattr(synth, "extractions") and synth.extractions:
            for ext in synth.extractions:
                p_ref = getattr(ext, "public_paper_ref", None) or (ext.get("public_paper_ref") if isinstance(ext, dict) else None)
                p_doi = getattr(ext, "paper_doi", None) or (ext.get("paper_doi") if isinstance(ext, dict) else None)
                if p_ref and p_doi:
                    paper_ref_map[p_ref] = p_doi
                    doi_paper_map[p_doi] = {"doi": p_doi, "title": f"Paper {p_ref}"}

        section_relink_map = getattr(synth, "section_relink_map", None) or (synth.get("section_relink_map") if isinstance(synth, dict) else None)
        comparison_table = getattr(synth, "comparison_table", None) or (synth.get("comparison_table") if isinstance(synth, dict) else None)

    # Process explicit papers list if passed
    if request.papers:
        for idx, p in enumerate(request.papers):
            p_ref = getattr(p, "public_paper_ref", None) or (p.get("public_paper_ref") if isinstance(p, dict) else f"P{idx+1}")
            p_doi = getattr(p, "paper_doi", None) or getattr(p, "doi", None) or (p.get("paper_doi") or p.get("doi") if isinstance(p, dict) else None)
            abstract = getattr(p, "abstract", None) or (p.get("abstract") if isinstance(p, dict) else None)
            title = getattr(p, "title", None) or (p.get("title") if isinstance(p, dict) else f"Paper {p_ref}")

            if p_ref and p_doi:
                paper_ref_map[p_ref] = p_doi
                doi_paper_map[p_doi] = {"doi": p_doi, "title": title, "abstract": abstract}

    # Process explicit top-level convenience maps if passed
    if request.paper_ref_map:
        paper_ref_map.update(request.paper_ref_map)
    if request.doi_paper_map:
        doi_paper_map.update(request.doi_paper_map)

    # Process explicit top-level narrative inputs
    if request.narrative_sentences:
        narrative_sentences.extend(request.narrative_sentences)
    elif request.narrative_text and not narrative_sentences:
        # Split raw narrative_text into sentence objects
        import re
        raw_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', request.narrative_text) if s.strip()]
        for s_idx, s_text in enumerate(raw_sents):
            refs = re.findall(r'\[(P\d+)\]', s_text)
            narrative_sentences.append({
                "sentence_id": s_idx,
                "sentence_text": s_text,
                "cited_paper_refs": refs
            })

    process_context = ProcessContext(
        process_id=request.process_id,
        paper_ref_map=paper_ref_map,
        doi_paper_map=doi_paper_map
    )

    return await service.run_verification(
        process_context=process_context,
        narrative_sentences=narrative_sentences,
        section_relink_map=section_relink_map,
        comparison_table=comparison_table
    )


# ---------------------------------------------------------------------------
# Phase Isolation Testing Endpoints
# ---------------------------------------------------------------------------

@router.post("/test/step0-bibliographic", response_model=PhaseStep0Response, tags=["Verification (Phase Testing)"])
async def test_step0_bibliographic(
    request: PhaseStep0Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 0 Test] Bibliographic Integrity Checker (0 LLM call deterministic existence check).
    """
    sentences = request.narrative_sentences
    if not sentences and request.narrative_text:
        import re
        raw_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', request.narrative_text) if s.strip()]
        for s_idx, s_text in enumerate(raw_sents):
            refs = re.findall(r'\[(P\d+)\]', s_text)
            sentences.append({
                "sentence_id": s_idx,
                "sentence_text": s_text,
                "cited_paper_refs": refs
            })

    ctx = ProcessContext(process_id=request.process_id, paper_ref_map=request.paper_ref_map)
    valid_sents, warnings = service.test_step0_bibliographic(sentences, ctx)
    return PhaseStep0Response(valid_sentences=valid_sents, integrity_warnings=warnings)


@router.post("/test/step1-decontextualize", response_model=PhaseStep1Response, tags=["Verification (Phase Testing)"])
async def test_step1_decontextualize(
    request: PhaseStep1Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 1 Test] Claim Decontextualizer & Segmenter (LLM atomic claim decomposition & speculative filter).
    """
    sentences = request.valid_sentences
    if not sentences and request.narrative_text:
        import re
        raw_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', request.narrative_text) if s.strip()]
        for s_idx, s_text in enumerate(raw_sents):
            refs = re.findall(r'\[(P\d+)\]', s_text)
            sentences.append({
                "sentence_id": s_idx,
                "sentence_text": s_text,
                "cited_paper_refs": refs
            })

    ctx = ProcessContext(process_id=request.process_id, paper_ref_map=request.paper_ref_map)
    atomic_claims = service.test_step1_decontextualize(sentences, ctx)
    return PhaseStep1Response(atomic_claims=atomic_claims)


@router.post("/test/step2-retrieve-evidence", response_model=PhaseStep2Response, tags=["Verification (Phase Testing)"])
async def test_step2_retrieve_evidence(
    request: PhaseStep2Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 2 Test] Scoped Evidence Retriever (BGE v1.5 Cosine sim Top-3 ranking + ComparisonTable match).
    """
    ctx = ProcessContext(
        process_id=request.process_id,
        paper_ref_map=request.paper_ref_map,
        doi_paper_map=request.doi_paper_map
    )
    passages, struct_ref = service.test_step2_retrieve_evidence(
        claim=request.claim,
        process_context=ctx,
        section_relink_map=request.section_relink_map,
        comparison_table=request.comparison_table,
        top_k=request.top_k
    )
    return PhaseStep2Response(passages=passages, structured_evidence=struct_ref)


@router.post("/test/step3-entailment-judge", response_model=PhaseStep3Response, tags=["Verification (Phase Testing)"])
async def test_step3_entailment_judge(
    request: PhaseStep3Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 3 Test] Warranted-Entailment Judge (Cascade Gate + 3-pass LLM escalation).
    """
    entailment = service.test_step3_entailment_judge(
        claim=request.claim,
        passages=request.passages,
        structured_evidence=request.structured_evidence
    )
    return PhaseStep3Response(entailment=entailment)


@router.post("/test/step4-conflict-detector", response_model=PhaseStep4Response, tags=["Verification (Phase Testing)"])
async def test_step4_conflict_detector(
    request: PhaseStep4Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 4 Test] Cross-Paper Conflict Detector (0-10 Likert intensity rating).
    """
    conflict_flag = service.test_step4_conflict_detector(
        claim=request.claim,
        passages=request.passages
    )
    return PhaseStep4Response(conflict_flag=conflict_flag)


@router.post("/test/step5-explanation-builder", response_model=PhaseStep5Response, tags=["Verification (Phase Testing)"])
async def test_step5_explanation_builder(
    request: PhaseStep5Request,
    service: VerificationService = Depends(get_verification_service)
):
    """
    [Step 5 Test] Explanation & Exposure Builder (Evidence-constrained summary explanation & VerificationClaimView).
    """
    claim_view = service.test_step5_explanation_builder(
        claim=request.claim,
        entailment=request.entailment,
        passages=request.passages,
        structured_evidence=request.structured_evidence,
        conflict_flag=request.conflict_flag
    )
    return PhaseStep5Response(claim_view=claim_view)


