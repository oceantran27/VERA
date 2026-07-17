"""
Layer 1 discovery router.

This file defines the public API surface for the monolith discovery module.
The endpoints are present now, but the workflow remains scaffold-only until
the real orchestration and persistence logic is implemented.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.dependencies import get_db
from app.modules.discovery.repository import DiscoveryRepository
from app.modules.discovery.schemas import (
    DiscoveryRunCreateRequest,
    DiscoveryRunResponse,
    StoredPaperResponse,
)
from app.modules.discovery.service import Layer1DiscoveryService

router = APIRouter(tags=["discovery"])


def get_discovery_service(db: Session = Depends(get_db)) -> Layer1DiscoveryService:
    """
    Build the discovery service with its repository dependency.

    The dependency is already shaped for the future monolith implementation,
    but the service itself still raises NotImplementedError.
    """
    return Layer1DiscoveryService(repository=DiscoveryRepository(db))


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
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Layer 1 discovery workflow is scaffold-only.",
    )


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
