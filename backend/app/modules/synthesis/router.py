"""
Router for Layer 2: Synthesis.
Exposes endpoints to extract structured data and execute synthesis workflows.
"""
from fastapi import APIRouter, Depends
from app.modules.synthesis.schemas import (
    StructuredExtractionRequest,
    StructuredExtractionResponse,
    SynthesisRequest,
    SynthesisResponse,
    PhaseAClusterRequest,
    PhaseBSchemaRequest,
    PhaseBExtractRequest,
    PhaseBExtractResponse,
    PhaseCTableRequest,
    PhaseDRelinkRequest,
    PhaseENarrativeRequest,
)
from app.modules.synthesis.service import SynthesisService, Layer2SynthesisService

router = APIRouter(prefix="/synthesis", tags=["synthesis"])


def get_synthesis_service() -> SynthesisService:
    return Layer2SynthesisService()


@router.post("/extract", response_model=StructuredExtractionResponse)
async def extract_structured_data(
    request: StructuredExtractionRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    Perform LLM-based structured extraction per paper abstract.
    """
    return await service.extract_structured_data(request)


@router.post("/run", response_model=SynthesisResponse)
async def run_synthesis(
    request: SynthesisRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    Run synthesis orchestrator over candidate paper inputs.
    """
    papers = []
    if request.papers:
        papers = request.papers
    elif request.paper_dois:
        papers = [
            {"paper_doi": doi, "title": f"Paper {doi}", "abstract": ""}
            for doi in request.paper_dois
        ]

    result = await service.run(papers)
    return SynthesisResponse(
        status=result.get("status", "COMPLETED"),
        extractions=result.get("extractions", []),
        clusters=result.get("clusters", []),
        comparison_table=result.get("comparison_table"),
        section_relink_map=result.get("section_relink_map"),
        narrative=result.get("narrative"),
        warning_data=result.get("warning_data"),
    )


# ---------------------------------------------------------------------------
# Phase Isolation Testing Endpoints
# ---------------------------------------------------------------------------

@router.post("/test/phase-a-cluster", tags=["Synthesis (Phase Testing)"])
async def test_phase_a_cluster(
    request: PhaseAClusterRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase A Test] Raw-Abstract Paper Clustering using BGE v1.5 embeddings + HDBSCAN.
    """
    return service.test_phase_a_cluster(request.papers)


@router.post("/test/phase-b-schema", tags=["Synthesis (Phase Testing)"])
async def test_phase_b_schema(
    request: PhaseBSchemaRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase B Test] Cluster Schema Generation (cluster_label + dynamic cluster_fields).
    """
    return service.test_phase_b_schema(request.rep_papers)


@router.post("/test/phase-b-extract", response_model=PhaseBExtractResponse, tags=["Synthesis (Phase Testing)"])
async def test_phase_b_extract(
    request: PhaseBExtractRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase B Test] Cluster-Conditioned Field Extraction with Heterogeneity Safeguard fallback.
    """
    extractions, triggered = service.test_phase_b_extract(request.cluster, request.papers)
    return PhaseBExtractResponse(extractions=extractions, triggered_safeguard=triggered)


@router.post("/test/phase-c-table", tags=["Synthesis (Phase Testing)"])
async def test_phase_c_table(
    request: PhaseCTableRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase C Test] 100% Rule-Based Comparison Table Building.
    """
    return service.test_phase_c_table(request.extractions, request.clusters)


@router.post("/test/phase-d-relink", tags=["Synthesis (Phase Testing)"])
async def test_phase_d_relink(
    request: PhaseDRelinkRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase D Test] Paper-Section Relinking (0 LLM call rule-based join).
    """
    return service.test_phase_d_relink(request.clusters, request.comparison_table)


@router.post("/test/phase-e-narrative", tags=["Synthesis (Phase Testing)"])
async def test_phase_e_narrative(
    request: PhaseENarrativeRequest,
    service: SynthesisService = Depends(get_synthesis_service),
):
    """
    [Phase E Test] Scoped Narrative Synthesis with Abstract Passthrough.
    """
    return service.test_phase_e_narrative(
        request.extractions, request.comparison_table, request.raw_papers, request.section_relink_map
    )






