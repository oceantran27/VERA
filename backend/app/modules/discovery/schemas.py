"""
DTO Schemas for Layer 1: Discovery endpoints.
"""
from typing import List
from pydantic import BaseModel
from app.shared.schemas.paper_metadata import PaperMetadata


class SearchRequest(BaseModel):
    """
    Search request input model.
    """
    query: str


class SearchResponse(BaseModel):
    """
    Search response output model.
    """
    query: str
    papers: List[PaperMetadata]
