"""
Router for Layer 3: Verification.
Exposes endpoints to run claim verification pipelines.
"""
from fastapi import APIRouter
from app.modules.verification.schemas import VerificationRequest, VerificationResponse
from app.modules.verification.service import VerificationOrchestrator

router = APIRouter(prefix="/verification", tags=["verification"])


@router.post("/run", response_model=VerificationResponse)
async def run_verification(request: VerificationRequest):
    """
    Run claim verification pipeline.
    """
    orchestrator = VerificationOrchestrator()
    result = await orchestrator.run(request.text)
    return VerificationResponse(
        claim_id="verification_run_1",
        label=result.get("label", "NOT_VERIFIED"),
        explanation=result.get("explanation", ""),
        veracity_score=result.get("veracity_score", 0.0)
    )
