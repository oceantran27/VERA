"""
Exceptions specific to Layer 3: Verification.
"""
from app.core.exceptions import VeraException


class VerificationException(VeraException):
    """Base exception for verification module."""
    pass


class VerificationError(VerificationException):
    """Alias for base verification exception."""
    pass


class BibliographicCheckError(VerificationException):
    """Raised when critical bibliographic integrity check fails."""
    pass


class ClaimSegmentationError(VerificationException):
    """Raised when text cannot be segmented into claims."""
    pass


class ClaimDecontextualizationError(VerificationException):
    """Raised when LLM claim decomposition or decontextualization fails."""
    pass


class EvidenceRetrievalError(VerificationException):
    """Raised when evidence index querying or sentence retrieval fails."""
    pass


class EntailmentJudgmentError(VerificationException):
    """Raised when entailment scoring fails."""
    pass

