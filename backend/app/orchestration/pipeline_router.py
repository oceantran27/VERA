"""
Router for pipeline orchestration.
Triggers end-to-end pipeline runs (Discovery -> Synthesis -> Verification) and polls their state.
"""
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


class PipelineRunRequest(BaseModel):
    claim: str


class PipelineRunResponse(BaseModel):
    run_id: str
    status: str


@router.post("/run", response_model=PipelineRunResponse)
async def run_pipeline(request: PipelineRunRequest):
    """
    Triggers end-to-end pipeline asynchronously.
    """
    return PipelineRunResponse(run_id="run_123", status="PENDING")


@router.get("/status/{run_id}", response_model=PipelineRunResponse)
async def get_pipeline_status(run_id: str):
    """
    Retrieves status of a pipeline run.
    """
    return PipelineRunResponse(run_id=run_id, status="DONE")
