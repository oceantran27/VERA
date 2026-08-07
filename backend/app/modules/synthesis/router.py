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
    Step 1: Perform LLM-based structured extraction per paper abstract.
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
        narrative=result.get("narrative"),
        warning_data=result.get("warning_data"),
    )




