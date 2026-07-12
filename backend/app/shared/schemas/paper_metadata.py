"""
Paper metadata schemas representing the output of Layer 1 (Discovery)
which serves as the input of Layer 2 (Synthesis) and Layer 3 (Verification).
"""
from typing import List, Optional
from pydantic import BaseModel


class PaperAuthor(BaseModel):
    name: str
    author_id: Optional[str] = None


class PaperMetadata(BaseModel):
    """
    Standard schema for a scientific paper's metadata.
    """
    doi: Optional[str] = None
    title: str
    authors: List[PaperAuthor] = []
    abstract: Optional[str] = None
    venue: Optional[str] = None
    year: Optional[int] = None
    citation_count: Optional[int] = None
    url: Optional[str] = None
    fulltext_pdf_url: Optional[str] = None
    is_retracted: bool = False
    full_text_available: bool = False
    pdf_source_type: Optional[str] = None
    relevance_score: Optional[float] = None
    relevance_explanation: Optional[str] = None


