"""
Phase C: Comparison Table Builder.
Constructs a comparative schema grid aligning different paper parameters per cluster.
100% rule-based data transform with zero LLM calls.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional

from app.modules.synthesis.schemas import (
    PaperExtraction,
    ExtractionCluster,
    ComparisonTable,
    ClusterComparisonTable,
    ComparisonSubGroup,
    ComparisonTableEntry,
)

logger = logging.getLogger(__name__)


class ComparisonTableBuilder:
    """
    Builds tabular comparison representations of paper results per approach cluster.
    """

    def build_table(
        self,
        extractions: List[PaperExtraction],
        clusters: List[ExtractionCluster],
    ) -> ComparisonTable:
        """
        Formats a comparison matrix by sub-grouping results by (metric_name, dataset) per cluster.
        """
        if not extractions or not clusters:
            return ComparisonTable()

        extraction_map: Dict[str, PaperExtraction] = {e.paper_doi: e for e in extractions}
        cluster_tables: List[ClusterComparisonTable] = []

        for cluster in clusters:
            # Map for sub-grouping: (normalized_metric, normalized_dataset) -> (display_metric, display_dataset, list[entries])
            subgroups_map: Dict[Tuple[str, str], Tuple[str, Optional[str], List[ComparisonTableEntry]]] = {}

            for member in cluster.members:
                ext = extraction_map.get(member.paper_doi)
                if not ext or not ext.results:
                    continue

                for res in ext.results:
                    norm_metric = (res.metric_name or "").strip().lower()
                    norm_dataset = (res.dataset or "").strip().lower()

                    if not norm_metric:
                        continue

                    key = (norm_metric, norm_dataset)

                    if key not in subgroups_map:
                        # Retain original case of metric_name and dataset for display
                        display_metric = res.metric_name.strip()
                        display_dataset = res.dataset.strip() if res.dataset else None
                        subgroups_map[key] = (display_metric, display_dataset, [])

                    entry = ComparisonTableEntry(
                        value=res.value,
                        condition=res.condition,
                        source_sentence_id=res.sentence_id,
                        source_paper_doi=ext.paper_doi,
                        public_paper_ref=ext.public_paper_ref,
                    )
                    subgroups_map[key][2].append(entry)

            # Build sub-groups list for this cluster
            sub_groups: List[ComparisonSubGroup] = []

            for (norm_m, norm_d), (disp_m, disp_d, entries) in subgroups_map.items():
                # Count distinct papers in this sub-group
                distinct_papers = len(set(e.source_paper_doi for e in entries))
                is_comparable = distinct_papers >= 2

                sub_groups.append(
                    ComparisonSubGroup(
                        metric_name=disp_m,
                        dataset=disp_d,
                        comparable=is_comparable,
                        entries=entries,
                    )
                )

            cluster_tables.append(
                ClusterComparisonTable(
                    cluster_label=cluster.cluster_label,
                    sub_groups=sub_groups,
                )
            )

        return ComparisonTable(clusters=cluster_tables)
