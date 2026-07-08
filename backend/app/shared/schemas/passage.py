"""
Evidence Passage schema representing entries in the Vector Store.
Used by Layer 2 (Synthesis) and Layer 3 (Verification).
"""
from typing import List, Optional
from pydantic import BaseModel


class Passage(BaseModel):
    """
    Represents a specific chunk of text (passage) from a paper.
    """
    id: str
    paper_doi: Optional[str] = None
    section_title: Optional[str] = None
    content: str
    page_number: Optional[int] = None
    score: Optional[float] = None  # Similarity/retrieval score
