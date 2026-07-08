"""
Exceptions specific to Layer 3: Verification.
"""
from app.core.exceptions import VeraException


class VerificationException(VeraException):
    """Base exception for verification module."""


class ClaimSegmentationError(VerificationException):
    """Raised when text cannot be segmented into claims."""


class EntailmentJudgmentError(VerificationException):
    """Raised when entailment scoring fails."""
