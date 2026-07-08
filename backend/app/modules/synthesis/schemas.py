"""
DTO Schemas for Layer 2: Synthesis endpoints.
"""
from typing import List, Dict, Any
from pydantic import BaseModel


class SynthesisRequest(BaseModel):
    """
    Synthesis request input containing list of DOIs to synthesize.
    """
    paper_dois: List[str]


class SynthesisResponse(BaseModel):
    """
    Synthesis response containing final comparison table and synthesized narrative.
    """
    comparison_table: Dict[str, Any]
    narrative: str
