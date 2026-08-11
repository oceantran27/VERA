"""
Orchestrator for Layer 2: Synthesis.
Coordinates Step 1 (Structured Extractor) through Step 5 components.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple

from app.modules.synthesis.components.structured_extractor import StructuredExtractor
from app.modules.synthesis.components.paper_clusterer import PaperClusterer
from app.modules.synthesis.components.cluster_schema_generator import ClusterSchemaGenerator
from app.modules.synthesis.components.comparison_table_builder import ComparisonTableBuilder
from app.modules.synthesis.components.paper_section_relinker import PaperSectionRelinker
from app.modules.synthesis.components.narrative_synthesizer import NarrativeSynthesizer
from app.modules.synthesis.schemas import (
    PaperInputSchema,
    StructuredExtractionRequest,
    StructuredExtractionResponse,
    ExtractionCluster,
    ComparisonTable,
    SectionRelinkMap,
    NarrativeSynthesis,
    PaperExtraction,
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
        cluster_schema_generator: Optional[ClusterSchemaGenerator] = None,
        comparison_table_builder: Optional[ComparisonTableBuilder] = None,
        paper_section_relinker: Optional[PaperSectionRelinker] = None,
        narrative_synthesizer: Optional[NarrativeSynthesizer] = None,
    ) -> None:
        self.structured_extractor = structured_extractor or StructuredExtractor()
        self.paper_clusterer = paper_clusterer or PaperClusterer()
        self.cluster_schema_generator = cluster_schema_generator or ClusterSchemaGenerator()
        self.comparison_table_builder = comparison_table_builder or ComparisonTableBuilder()
        self.paper_section_relinker = paper_section_relinker or PaperSectionRelinker()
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
        Executes Layer 2 synthesis workflow:
        Phase A (Raw Clustering) -> Phase B (Cluster Schema & Extraction) -> Phase C (Comparison Table) -> Phase D (Relinking) -> Phase E (Scoped Narrative) -> Phase F (Citation & Entailment Check).
        """
        paper_inputs = [
            paper if isinstance(paper, PaperInputSchema) else PaperInputSchema(**paper)
            for paper in papers
        ]
        papers_map = {p.paper_doi: p for p in paper_inputs}

        # Phase A: Raw-Abstract Thematic Clustering
        logger.info(f"Starting Phase A Raw-Abstract Clustering for {len(paper_inputs)} paper(s)...")
        clusters: List[ExtractionCluster] = self.paper_clusterer.cluster(
            raw_papers=paper_inputs,
        )
        logger.info(f"Completed Phase A Clustering. Produced {len(clusters)} cluster(s).")

        # Phase B: Cluster-Conditioned Schema Generation (1 LLM call/cluster) & Extraction
        logger.info("Starting Phase B Cluster-Conditioned Schema Generation & Extraction...")
        all_extractions: List[PaperExtraction] = []
        fallback_generic_clusters: List[str] = []

        for cluster in clusters:
            if cluster.cluster_label == self.paper_clusterer.UNGROUPED_LABEL:
                cluster.cluster_fields = self.cluster_schema_generator.DEFAULT_FALLBACK_FIELDS
                cluster.schema_used = "generic"
            else:
                # Select top 5 representative papers in this cluster
                cluster_member_papers = [papers_map[m.paper_doi] for m in cluster.members if m.paper_doi in papers_map]
                rep_papers = self.paper_clusterer._select_representative_papers(cluster_member_papers)

                # Generate cluster label + fields in 1 LLM call
                schema_res = self.cluster_schema_generator.generate_cluster_schema(rep_papers)
                cluster.cluster_label = schema_res.cluster_label
                cluster.cluster_fields = schema_res.cluster_fields
                cluster.schema_used = "cluster_conditioned"

            # Perform cluster-conditioned extraction with Heterogeneity Safeguard
            cluster_extractions, triggered_safeguard = self.structured_extractor.extract_cluster_batch(
                cluster=cluster,
                papers_map=papers_map,
                fallback_threshold=0.5,
            )
            if triggered_safeguard:
                fallback_generic_clusters.append(cluster.cluster_label)

            all_extractions.extend(cluster_extractions)

        # Deduplicate extractions by paper_doi
        unique_extractions_map: Dict[str, PaperExtraction] = {}
        for ext in all_extractions:
            if ext.paper_doi not in unique_extractions_map or ext.extraction_confidence == "HIGH":
                unique_extractions_map[ext.paper_doi] = ext
        final_extractions = [unique_extractions_map[p.paper_doi] for p in paper_inputs if p.paper_doi in unique_extractions_map]

        # Phase C: Comparison Table Building (100% rule-based)
        logger.info("Starting Phase C Comparison Table Building...")
        comparison_table: ComparisonTable = self.comparison_table_builder.build_table(
            extractions=final_extractions,
            clusters=clusters,
        )
        logger.info(f"Completed Phase C Comparison Table Building across {len(comparison_table.clusters)} cluster tables.")

        # Phase D: Paper-Section Relinking (0 LLM call, rule-based join)
        logger.info("Starting Phase D Paper-Section Relinking...")
        section_relink_map: SectionRelinkMap = self.paper_section_relinker.relink(
            clusters=clusters,
            comparison_table=comparison_table,
        )

        # Phase E: Scoped Narrative Synthesis
        logger.info("Starting Phase E Scoped Narrative Synthesis...")
        narrative: NarrativeSynthesis = self.narrative_synthesizer.synthesize_scoped(
            extractions=final_extractions,
            comparison_table=comparison_table,
            raw_papers=paper_inputs,
            section_relink_map=section_relink_map,
        )
        logger.info(
            f"Completed Phase E Narrative Synthesis. Sentences: {len(narrative.sentences)}, Missing papers: {len(narrative.missing_papers)}"
        )

        # Determine overall status and warning metadata
        has_low_confidence = any(e.extraction_confidence == "LOW" for e in final_extractions)
        has_warnings = bool(
            narrative.missing_papers
            or has_low_confidence
            or fallback_generic_clusters
        )

        status = "COMPLETED_WITH_WARNINGS" if has_warnings else "COMPLETED"

        warning_data: Dict[str, Any] = {
            "papers_missing_from_narrative": narrative.missing_papers,
            "fallback_generic_clusters": fallback_generic_clusters,
        }

        return {
            "status": status,
            "extractions": final_extractions,
            "clusters": clusters,
            "comparison_table": comparison_table,
            "section_relink_map": section_relink_map,
            "narrative": narrative,
            "warning_data": warning_data if has_warnings else None,
        }

    # Phase Isolation Testing Methods
    def test_phase_a_cluster(self, raw_papers: List[PaperInputSchema]) -> List[ExtractionCluster]:
        """Test Phase A: Raw-Abstract Clustering."""
        return self.paper_clusterer.cluster(raw_papers=raw_papers)

    def test_phase_b_schema(self, rep_papers: List[PaperInputSchema]) -> Any:
        """Test Phase B: Cluster Schema Generation."""
        return self.cluster_schema_generator.generate_cluster_schema(rep_papers=rep_papers)

    def test_phase_b_extract(
        self, cluster: ExtractionCluster, papers: List[PaperInputSchema]
    ) -> Tuple[List[PaperExtraction], bool]:
        """Test Phase B: Cluster-Conditioned Extraction + Safeguard."""
        papers_map = {p.paper_doi: p for p in papers}
        return self.structured_extractor.extract_cluster_batch(cluster=cluster, papers_map=papers_map)

    def test_phase_c_table(
        self, extractions: List[PaperExtraction], clusters: List[ExtractionCluster]
    ) -> ComparisonTable:
        """Test Phase C: Comparison Table Building."""
        return self.comparison_table_builder.build_table(extractions=extractions, clusters=clusters)

    def test_phase_d_relink(
        self, clusters: List[ExtractionCluster], comparison_table: ComparisonTable
    ) -> SectionRelinkMap:
        """Test Phase D: Paper-Section Relinking."""
        return self.paper_section_relinker.relink(clusters=clusters, comparison_table=comparison_table)

    def test_phase_e_narrative(
        self,
        extractions: List[PaperExtraction],
        comparison_table: ComparisonTable,
        raw_papers: List[PaperInputSchema],
        section_relink_map: SectionRelinkMap,
    ) -> NarrativeSynthesis:
        """Test Phase E: Scoped Narrative Synthesis."""
        return self.narrative_synthesizer.synthesize_scoped(
            extractions=extractions,
            comparison_table=comparison_table,
            raw_papers=raw_papers,
            section_relink_map=section_relink_map,
        )









# Class aliases for backward compatibility and spec alignment
SynthesisOrchestrator = SynthesisService
Layer2SynthesisService = SynthesisService

