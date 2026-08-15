"""
Common enums used throughout the system (Layer 1, 2, and 3).
"""
from enum import Enum


class VerificationLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    SUPPORT = "SUPPORT"
    REFUTE = "REFUTE"
    CONFLICTING = "CONFLICTING"
    INVALID_CITATION = "INVALID_CITATION"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
    NOT_VERIFIED = "NOT_VERIFIED"


class StructureConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class SourceType(str, Enum):
    SEMANTIC_SCHOLAR = "SEMANTIC_SCHOLAR"
    ARXIV = "ARXIV"
    OPENALEX = "OPENALEX"
    CROSSREF = "CROSSREF"
