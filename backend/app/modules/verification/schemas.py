"""
DTO Schemas for Layer 3: Verification endpoints.
"""
from pydantic import BaseModel


class VerificationRequest(BaseModel):
    """
    Verification request input model containing text to verify.
    """
    text: str


class VerificationResponse(BaseModel):
    """
    Verification response model.
    """
    claim_id: str
    label: str
    explanation: str
    veracity_score: float

