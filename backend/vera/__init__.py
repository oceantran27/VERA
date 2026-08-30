"""
VERA: Multi-Agent Scientific Literature Synthesis & Verification System.
"""

from vera.agents import (
    ExtractionAgent,
    SearchAgent,
    SynthesisAgent,
    VerificationAgent,
    WriterAgent,
)
from vera.config import settings
from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import LLMClient, configure_dspy, dspy_context
from vera.pipeline import PipelineService, ResearchPipeline
from vera.schemas import (
    EntailmentLabel,
    Paper,
    PaperExtraction,
    RelatedWorkDraft,
    ReportReference,
    ResearchReport,
    SearchResults,
    StatusEvent,
    SynthesisOutput,
    ThematicCluster,
    VerificationReport,
    VerifiedClaim,
)

__version__ = "0.2.0"
__all__ = [
    "settings",
    "SearchAgent",
    "ExtractionAgent",
    "SynthesisAgent",
    "WriterAgent",
    "VerificationAgent",
    "PipelineService",
    "ResearchPipeline",
    "LLMClient",
    "EmbeddingClient",
    "cosine_similarity",
    "configure_dspy",
    "dspy_context",
    "Paper",
    "SearchResults",
    "PaperExtraction",
    "ThematicCluster",
    "SynthesisOutput",
    "RelatedWorkDraft",
    "ReportReference",
    "EntailmentLabel",
    "VerifiedClaim",
    "VerificationReport",
    "ResearchReport",
    "StatusEvent",
]
