"""
Router for Layer 2: Synthesis.
Exposes endpoints to extract structured data and run synthesis reports.
"""
from fastapi import APIRouter
from app.modules.synthesis.schemas import SynthesisRequest, SynthesisResponse
from app.modules.synthesis.service import SynthesisOrchestrator

router = APIRouter(prefix="/synthesis", tags=["synthesis"])


@router.post("/run", response_model=SynthesisResponse)
async def run_synthesis(request: SynthesisRequest):
    """
    Run fulltext parsing and synthesis orchestrator over a set of papers.
    """
    orchestrator = SynthesisOrchestrator()
    result = await orchestrator.run(request.paper_dois)
    return SynthesisResponse(
        comparison_table=result.get("comparison_table", {}),
        narrative=result.get("narrative", "")
    )
