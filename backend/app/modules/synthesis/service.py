"""
Orchestrator for Layer 2: Synthesis.
Coordinates Step 1 (Structured Extractor) through Step 5 components.
"""
import logging
from typing import List, Dict, Any, Optional

from app.modules.synthesis.components.structured_extractor import StructuredExtractor
from app.modules.synthesis.components.paper_clusterer import PaperClusterer
from app.modules.synthesis.components.comparison_table_builder import ComparisonTableBuilder
from app.modules.synthesis.components.narrative_synthesizer import NarrativeSynthesizer
from app.modules.synthesis.schemas import (
    PaperInputSchema,
    StructuredExtractionRequest,
    StructuredExtractionResponse,
    ExtractionCluster,
    ComparisonTable,
    NarrativeSynthesis,
)

logger = logging.getLogger(__name__)


class SynthesisService:
    """
    Service layer orchestrator for Layer 2 Synthesis workflow.
    """

    def __init__(
        self,
        structured_extractor: Optional[StructuredExtractor] = None,
        paper_clusterer: Optional[PaperClusterer] = None,
        comparison_table_builder: Optional[ComparisonTableBuilder] = None,
        narrative_synthesizer: Optional[NarrativeSynthesizer] = None,
    ) -> None:
        self.structured_extractor = structured_extractor or StructuredExtractor()
        self.paper_clusterer = paper_clusterer or PaperClusterer()
        self.comparison_table_builder = comparison_table_builder or ComparisonTableBuilder()
        self.narrative_synthesizer = narrative_synthesizer or NarrativeSynthesizer()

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
        Executes Layer 2 synthesis workflow (Step 1 -> Step 2 -> Step 3 -> Step 4).
        """
        paper_inputs = [
            paper if isinstance(paper, PaperInputSchema) else PaperInputSchema(**paper)
            for paper in papers
        ]

        # Step 1: Structured Extraction
        extraction_response = await self.extract_structured_data(
            StructuredExtractionRequest(papers=paper_inputs)
        )

        # Step 2: Grouping & Clustering
        logger.info(f"Starting Step 2 Grouping & Clustering for {len(extraction_response.extractions)} paper extractions...")
        clusters: List[ExtractionCluster] = self.paper_clusterer.cluster(
            extractions=extraction_response.extractions,
            raw_papers=paper_inputs,
        )
        logger.info(f"Completed Step 2 Grouping & Clustering. Produced {len(clusters)} cluster(s).")

        # Step 3: Comparison Table Building
        logger.info("Starting Step 3 Comparison Table Building...")
        comparison_table: ComparisonTable = self.comparison_table_builder.build_table(
            extractions=extraction_response.extractions,
            clusters=clusters,
        )
        logger.info(f"Completed Step 3 Comparison Table Building across {len(comparison_table.clusters)} cluster tables.")

        # Step 4: Narrative Synthesis Generation
        logger.info("Starting Step 4 Narrative Synthesis Generation...")
        narrative: NarrativeSynthesis = self.narrative_synthesizer.synthesize(
            extractions=extraction_response.extractions,
            comparison_table=comparison_table,
        )
        logger.info(
            f"Completed Step 4 Narrative Synthesis. Surviving sentences: {len(narrative.sentences)}, Dropped: {len(narrative.excluded_sentences)}, Missing papers: {len(narrative.missing_papers)}"
        )

        # Determine overall status and warning metadata
        has_low_confidence = any(e.extraction_confidence == "LOW" for e in extraction_response.extractions)
        has_warnings = bool(
            extraction_response.excluded_papers
            or narrative.excluded_sentences
            or narrative.missing_papers
            or has_low_confidence
        )

        status = "COMPLETED_WITH_WARNINGS" if has_warnings else "COMPLETED"

        warning_data: Dict[str, Any] = {
            "excluded_paper_count": len(extraction_response.excluded_papers),
            "excluded_sentence_count": len(narrative.excluded_sentences),
            "papers_missing_from_narrative": narrative.missing_papers,
            "excluded_sentences": narrative.excluded_sentences,
            "excluded_papers": extraction_response.excluded_papers,
        }

        return {
            "status": status,
            "extractions": extraction_response.extractions,
            "clusters": clusters,
            "comparison_table": comparison_table,
            "narrative": narrative,
            "warning_data": warning_data if has_warnings else None,
        }





# Class aliases for backward compatibility and spec alignment
SynthesisOrchestrator = SynthesisService
Layer2SynthesisService = SynthesisService

