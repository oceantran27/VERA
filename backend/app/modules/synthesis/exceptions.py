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


class ExtractionProvenanceError(SynthesisException):
    """Raised when a non-null extracted field lacks a valid sentence_id provenance."""


class NarrativeGenerationError(SynthesisException):
    """Raised when narrative generation LLM call fails or response output is unparseable."""


