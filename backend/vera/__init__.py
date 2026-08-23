"""
VERA: Evidence-Based Scientific Claim Verification System.
"""

from vera.config import settings
from vera.discovery import DiscoveryService
from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import LLMClient
from vera.pipeline import PipelineService
from vera.schemas import (
    AtomicClaim,
    DiscoveryPaperResponse,
    DiscoveryRunRequest,
    DiscoveryRunResponse,
    ExtractionCluster,
    PaperExtraction,
    PaperInputSchema,
    PipelineRunResult,
    ProcessContext,
    SynthesisResponse,
    VerificationClaimView,
    VerificationRunResponse,
)
from vera.synthesis import SynthesisService
from vera.verification import VerificationService

__version__ = "0.1.0"
__all__ = [
    "settings",
    "DiscoveryService",
    "SynthesisService",
    "VerificationService",
    "PipelineService",
    "LLMClient",
    "EmbeddingClient",
    "cosine_similarity",
    "PaperInputSchema",
    "DiscoveryRunResponse",
    "SynthesisResponse",
    "VerificationRunResponse",
    "PipelineRunResult",
    "ProcessContext",
    "AtomicClaim",
    "PaperExtraction",
    "ExtractionCluster",
    "VerificationClaimView",
]
