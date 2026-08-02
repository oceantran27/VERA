"""
Orchestrator for Layer 2: Synthesis.
Coordinates Step 1 (Structured Extractor) through Step 5 components.
"""
import logging
from typing import List, Dict, Any, Optional

from app.modules.synthesis.components.structured_extractor import StructuredExtractor
from app.modules.synthesis.schemas import (
    PaperInputSchema,
    StructuredExtractionRequest,
    StructuredExtractionResponse,
)

logger = logging.getLogger(__name__)


class SynthesisService:
    """
    Service layer orchestrator for Layer 2 Synthesis workflow.
    """

    def __init__(
        self,
        structured_extractor: Optional[StructuredExtractor] = None,
    ) -> None:
        self.structured_extractor = structured_extractor or StructuredExtractor()

    async def extract_structured_data(
        self, request: StructuredExtractionRequest
    ) -> StructuredExtractionResponse:
        """
        Executes Step 1: Structured Extraction across a batch of papers.
        """
        logger.info(f"Starting structured extraction for {len(request.papers)} paper(s)...")
        response = self.structured_extractor.extract_batch(request.papers)
        logger.info(
            f"Completed structured extraction. Extracted: {len(response.extractions)}, Excluded: {len(response.excluded_papers)}"
        )
        return response

    async def run(self, papers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Executes Layer 2 synthesis workflow starting from Step 1 structured extraction.
        """
        paper_inputs = [
            paper if isinstance(paper, PaperInputSchema) else PaperInputSchema(**paper)
            for paper in papers
        ]
        extraction_response = await self.extract_structured_data(
            StructuredExtractionRequest(papers=paper_inputs)
        )
        return {
            "extractions": extraction_response.extractions,
            "excluded_papers": extraction_response.excluded_papers,
            "warning_data": extraction_response.warning_data,
            "comparison_table": {},
            "narrative": "Draft synthesis of the literature.",
        }


# Class aliases for backward compatibility and spec alignment
SynthesisOrchestrator = SynthesisService
Layer2SynthesisService = SynthesisService

