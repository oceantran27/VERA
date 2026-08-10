"""
Phase D: Paper-Section Relinker.
Rule-based join component (0 LLM call) that maps synthesis section keys (clusters)
to eligible paper DOIs for scoped citation and synthesis verification boundaries.
"""
import logging
from typing import Dict, List, Optional

from app.modules.synthesis.schemas import (
    ExtractionCluster,
    ComparisonTable,
    SectionRelinkMap,
)

logger = logging.getLogger(__name__)


class PaperSectionRelinker:
    """
    Constructs a deterministic mapping between synthesis sections/clusters
    and eligible paper DOIs. Zero LLM calls.
    """

    def relink(
        self,
        clusters: List[ExtractionCluster],
        comparison_table: Optional[ComparisonTable] = None,
    ) -> SectionRelinkMap:
        """
        Builds SectionRelinkMap mapping cluster_label to eligible paper DOIs.
        """
        section_papers: Dict[str, List[str]] = {}

        for cluster in clusters:
            section_key = cluster.cluster_label
            # Collect unique paper DOIs belonging to this cluster
            eligible_dois = sorted(list({member.paper_doi for member in cluster.members}))
            section_papers[section_key] = eligible_dois

        logger.info(
            f"Completed Phase D Paper-Section Relinking across {len(section_papers)} section(s)."
        )
        return SectionRelinkMap(section_papers=section_papers)
