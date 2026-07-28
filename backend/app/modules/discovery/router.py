"""
Layer 1 discovery router.

This file defines the public API surface for the monolith discovery module.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.modules.discovery.schemas import (
    DiscoveryRunCreateRequest,
    DiscoveryRunResponse,
    StoredPaperResponse,
)
from app.modules.discovery.service import Layer1DiscoveryService

router = APIRouter(tags=["discovery"])


def get_discovery_service() -> Layer1DiscoveryService:
    """Build the discovery service without any database dependency."""
    return Layer1DiscoveryService()


@router.post(
    "/discovery-runs",
    response_model=DiscoveryRunResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_discovery_run(
    request: DiscoveryRunCreateRequest,
    _service: Layer1DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryRunResponse:
    """Create and execute a Layer 1 discovery run."""
    return await _service.create_discovery_run(request)


@router.get("/discovery-runs/{discovery_run_id}", response_model=DiscoveryRunResponse)
async def get_discovery_run(
    discovery_run_id: str,
    _service: Layer1DiscoveryService = Depends(get_discovery_service),
) -> DiscoveryRunResponse:
    """Retrieve a stored discovery result by public run identifier."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Discovery run lookup is scaffold-only for {discovery_run_id}.",
    )


@router.get("/papers", response_model=StoredPaperResponse)
async def get_paper_by_doi(
    doi: str,
    _service: Layer1DiscoveryService = Depends(get_discovery_service),
) -> StoredPaperResponse:
    """Retrieve a stored canonical paper by DOI."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Paper lookup is scaffold-only for DOI {doi}.",
    )
