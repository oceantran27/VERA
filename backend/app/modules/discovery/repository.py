"""
Repository for caching and querying paper metadata candidates in database.
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from app.shared.schemas.paper_metadata import PaperMetadata


class DiscoveryRepository:
    """
    Handles database operations for storing and fetching discovered papers.
    """
    def __init__(self, db: Session):
        self.db = db

    def cache_paper(self, paper: PaperMetadata) -> None:
        """
        Saves paper metadata to local DB cache.
        """
        pass

    def get_cached_paper_by_doi(self, doi: str) -> Optional[PaperMetadata]:
        """
        Retrieves a cached paper by its DOI.
        """
        return None
