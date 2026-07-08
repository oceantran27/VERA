"""
Exceptions specific to Layer 2: Synthesis.
"""
from app.core.exceptions import VeraException


class SynthesisException(VeraException):
    """Base exception for synthesis module."""


class ParsingError(SynthesisException):
    """Raised when PDF parsing fails completely."""


class ExtractionError(SynthesisException):
    """Raised when LLM-based structured extraction fails."""
