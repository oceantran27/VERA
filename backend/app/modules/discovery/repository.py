"""
Discovery persistence boundary.

This repository will own database reads/writes for discovery runs, queries,
canonical papers, retrieval provenance, and per-run rankings.

It intentionally exposes only structural methods for now.
"""
from __future__ import annotations

from sqlalchemy.orm import Session


class DiscoveryRepository:
    """
    Persistence facade for Layer 1.

    The repository will later translate between SQLAlchemy entities and the
    API-facing discovery DTOs.
    """

    def __init__(self, db: Session | None = None) -> None:
        self.db = db

    def create_discovery_run(self, *_args, **_kwargs):
        """Create a discovery run record."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")

    def get_discovery_run(self, *_args, **_kwargs):
        """Fetch a discovery run and its derived result snapshot."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")

    def get_paper_by_doi(self, *_args, **_kwargs):
        """Lookup a stored canonical paper by normalized DOI."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")

    def upsert_canonical_paper(self, *_args, **_kwargs):
        """Insert or update a canonical paper record."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")

    def store_retrieval_provenance(self, *_args, **_kwargs):
        """Record which query retrieved which paper and at what rank."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")

    def store_ranked_papers(self, *_args, **_kwargs):
        """Persist the per-run ranked paper list."""
        raise NotImplementedError("Discovery persistence is not implemented yet.")
