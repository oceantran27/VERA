"""
Claim schema representing atomic scientific assertions.
Output of Layer 2-Step 4 and input of Layer 3-Step 1.
"""
from typing import List, Optional
from pydantic import BaseModel
from app.shared.schemas.enums import VerificationLabel


class Claim(BaseModel):
    """
    Represents an atomic, testable claim extracted from synthesis.
    """
    id: str
    text: str
    context: Optional[str] = None  # Original surrounding context
    source_paper_doi: Optional[str] = None
    verification_status: VerificationLabel = VerificationLabel.NOT_VERIFIED
