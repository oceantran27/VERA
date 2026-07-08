"""
Router for Layer 1: Discovery.
Exposes endpoints to search and retrieve relevant scientific papers.
"""
from fastapi import APIRouter, Depends
from app.modules.discovery.schemas import SearchRequest, SearchResponse
from app.modules.discovery.service import DiscoveryOrchestrator

router = APIRouter(prefix="/discovery", tags=["discovery"])


@router.post("/search", response_model=SearchResponse)
async def search_papers(request: SearchRequest):
    """
    Search and retrieve ranked papers based on a user claim/query.
    """
    orchestrator = DiscoveryOrchestrator()
    results = await orchestrator.run(request.query)
    return SearchResponse(query=request.query, papers=results)
