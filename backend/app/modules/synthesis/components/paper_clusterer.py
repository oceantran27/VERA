"""
Step 2: Paper Clusterer (Extraction Clusterer).
Groups papers into methodology-based clusters using HDBSCAN over dense embeddings,
detects boundary cases, ranks representative members (recency-aware), and generates cluster labels via LLM.
"""
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.cluster import HDBSCAN

from app.config import settings
from app.infrastructure.llm.prompt_loader import load_prompt
from app.infrastructure.llm.provider import BaseLLMProvider, LLMProviderFactory
from app.modules.discovery.components.embedding_provider import (
    BaseEmbeddingProvider,
    EmbeddingProviderFactory,
)
from app.modules.synthesis.schemas import (
    PaperExtraction,
    PaperInputSchema,
    ExtractionCluster,
    ExtractionClusterMember,
)

logger = logging.getLogger(__name__)


class PaperClusterer:
    """
    Groups extracted papers into clusters using HDBSCAN over embedding vectors,
    detects boundary cases, selects representative members, and generates cluster labels.
    """

    CLUSTER_SELECTION_EPSILON = 0.15
    BOUNDARY_DELTA_THRESHOLD = 0.05
    UNGROUPED_LABEL = "Ungrouped"

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.CHEAP_LLM_MODEL
        self.llm_provider = llm_provider or LLMProviderFactory.get_provider(self.model_name)
        # Re-use the shared embedding provider singleton from discovery (default BGE v1.5)
        self.embedding_provider = embedding_provider or EmbeddingProviderFactory.get_provider()

    def cluster(
        self,
        extractions: List[PaperExtraction],
        raw_papers: Optional[List[PaperInputSchema]] = None,
    ) -> List[ExtractionCluster]:
        """
        Main entry point for grouping & clustering extracted papers.
        """
        if not extractions:
            return []

        paper_metadata_map: Dict[str, PaperInputSchema] = {}
        if raw_papers:
            for p in raw_papers:
                paper_metadata_map[p.paper_doi] = p

        # Step 2.1 & Short-circuit check: Filter papers with non-null approach_type
        eligible_extractions: List[PaperExtraction] = []
        ungrouped_extractions: List[PaperExtraction] = []

        for ext in extractions:
            if ext.approach_type and ext.approach_type.strip():
                eligible_extractions.append(ext)
            else:
                ungrouped_extractions.append(ext)

        # Short-circuit check: Fewer than 3 papers total with non-null approach_type
        if len(eligible_extractions) < 3:
            logger.info(
                f"Fewer than 3 papers ({len(eligible_extractions)}) have non-null approach_type. Short-circuiting to single '{self.UNGROUPED_LABEL}' cluster."
            )
            all_members = [
                ExtractionClusterMember(
                    paper_doi=ext.paper_doi,
                    public_paper_ref=ext.public_paper_ref,
                    is_boundary_case=False,
                )
                for ext in extractions
            ]
            return [
                ExtractionCluster(
                    cluster_label=self.UNGROUPED_LABEL,
                    cluster_order=1,
                    members=all_members,
                )
            ]

        # Step 2.1: Embed concatenated text ("method + approach_type")
        texts_to_embed = [
            f"{(ext.method or '').strip()} {(ext.approach_type or '').strip()}".strip()
            for ext in eligible_extractions
        ]
        logger.info(f"Batch embedding {len(texts_to_embed)} paper approach text(s)...")
        embeddings = self.embedding_provider.encode_passages(texts_to_embed)

        # Step 2.2: Cluster using HDBSCAN (metric="cosine")
        hdbscan = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=self.CLUSTER_SELECTION_EPSILON,
            metric="cosine",
        )
        labels = hdbscan.fit_predict(embeddings)

        # Organize papers into cluster index mapping (label -> list of eligible_extractions indices)
        clusters_map: Dict[int, List[int]] = {}
        noise_indices: List[int] = []

        for idx, label in enumerate(labels):
            if label == -1:
                noise_indices.append(idx)
            else:
                if label not in clusters_map:
                    clusters_map[label] = []
                clusters_map[label].append(idx)

        # Step 2.3: Boundary Cases Detection
        # Compute centroid (mean unit vector) for each cluster
        cluster_centroids: Dict[int, np.ndarray] = {}
        for label, idx_list in clusters_map.items():
            cluster_vecs = embeddings[idx_list]
            mean_vec = np.mean(cluster_vecs, axis=0)
            norm = np.linalg.norm(mean_vec)
            cluster_centroids[label] = mean_vec / (norm if norm != 0 else 1e-9)

        # Track boundary assignments: {cluster_label: set(paper_doi)}
        boundary_assignments: Dict[int, set] = {label: set() for label in clusters_map}

        for idx, label in enumerate(labels):
            if label == -1:
                continue
            paper_vec = embeddings[idx]
            paper_norm = np.linalg.norm(paper_vec)
            normalized_paper_vec = paper_vec / (paper_norm if paper_norm != 0 else 1e-9)

            best_sim = float(np.dot(normalized_paper_vec, cluster_centroids[label]))
            second_best_sim = -1.0
            second_best_cluster = -1

            for other_label, centroid in cluster_centroids.items():
                if other_label == label:
                    continue
                sim = float(np.dot(normalized_paper_vec, centroid))
                if sim > second_best_sim:
                    second_best_sim = sim
                    second_best_cluster = other_label

            if second_best_cluster != -1 and (best_sim - second_best_sim <= self.BOUNDARY_DELTA_THRESHOLD):
                # Mark as boundary case for primary cluster AND add to second cluster
                ext = eligible_extractions[idx]
                boundary_assignments[label].add(ext.paper_doi)
                boundary_assignments[second_best_cluster].add(ext.paper_doi)

        # Build final list of ExtractionCluster objects
        final_clusters: List[ExtractionCluster] = []
        cluster_order_counter = 1

        for label in sorted(clusters_map.keys()):
            idx_list = clusters_map[label]
            cluster_member_extractions = [eligible_extractions[i] for i in idx_list]

            # Step 2.4: Select representative members (recency & citation aware)
            rep_members = self._select_representative_members(
                cluster_member_extractions, paper_metadata_map
            )

            # Step 2.5: Generate cluster_label via LLM
            cluster_label_text = self._generate_cluster_label(rep_members)

            # Build member list for this cluster
            cluster_members: List[ExtractionClusterMember] = []
            seen_dois = set()

            for ext in cluster_member_extractions:
                is_boundary = ext.paper_doi in boundary_assignments[label]
                cluster_members.append(
                    ExtractionClusterMember(
                        paper_doi=ext.paper_doi,
                        public_paper_ref=ext.public_paper_ref,
                        is_boundary_case=is_boundary,
                    )
                )
                seen_dois.add(ext.paper_doi)

            # Add boundary-flagged second-choice papers if not already present
            for idx in range(len(eligible_extractions)):
                ext = eligible_extractions[idx]
                if ext.paper_doi not in seen_dois and ext.paper_doi in boundary_assignments[label]:
                    cluster_members.append(
                        ExtractionClusterMember(
                            paper_doi=ext.paper_doi,
                            public_paper_ref=ext.public_paper_ref,
                            is_boundary_case=True,
                        )
                    )
                    seen_dois.add(ext.paper_doi)

            final_clusters.append(
                ExtractionCluster(
                    cluster_label=cluster_label_text,
                    cluster_order=cluster_order_counter,
                    members=cluster_members,
                )
            )
            cluster_order_counter += 1

        # Add "Ungrouped" cluster if there are noise papers or papers with null approach_type
        ungrouped_members: List[ExtractionClusterMember] = []
        for i in noise_indices:
            ext = eligible_extractions[i]
            ungrouped_members.append(
                ExtractionClusterMember(
                    paper_doi=ext.paper_doi,
                    public_paper_ref=ext.public_paper_ref,
                    is_boundary_case=False,
                )
            )
        for ext in ungrouped_extractions:
            ungrouped_members.append(
                ExtractionClusterMember(
                    paper_doi=ext.paper_doi,
                    public_paper_ref=ext.public_paper_ref,
                    is_boundary_case=False,
                )
            )

        if ungrouped_members:
            final_clusters.append(
                ExtractionCluster(
                    cluster_label=self.UNGROUPED_LABEL,
                    cluster_order=cluster_order_counter,
                    members=ungrouped_members,
                )
            )

        return final_clusters

    def _select_representative_members(
        self,
        extractions: List[PaperExtraction],
        metadata_map: Dict[str, PaperInputSchema],
        top_k: int = 5,
    ) -> List[PaperExtraction]:
        """
        Selects top_k representative member extractions using recency and citation scoring.
        Formula: 0.5 * recency_score + 0.5 * citation_score (tie-breaker: Layer 1 rank_position).
        """
        if len(extractions) <= top_k:
            return extractions

        max_citations = max([metadata_map.get(e.paper_doi, PaperInputSchema(paper_doi=e.paper_doi, title="")).citation_count or 0 for e in extractions] + [1])
        current_year = datetime.now(timezone.utc).year

        scored: List[Tuple[float, int, PaperExtraction]] = []

        for ext in extractions:
            meta = metadata_map.get(ext.paper_doi) or PaperInputSchema(paper_doi=ext.paper_doi, title="")
            cit_count = max(0, meta.citation_count or 0)

            # Citation score
            s_citation = float(np.log(1 + cit_count) / np.log(1 + max(1, max_citations)))
            s_citation = max(0.0, min(1.0, s_citation))

            # Recency score
            s_recency = 0.5
            if meta.published_date:
                try:
                    pub_year = int(str(meta.published_date)[:4])
                    age_years = max(0, current_year - pub_year)
                    s_recency = max(0.0, 1.0 - (age_years / 15.0))
                except (ValueError, TypeError):
                    s_recency = 0.5

            composite = 0.5 * s_recency + 0.5 * s_citation
            rank_pos = meta.rank_position if meta.rank_position is not None else 999
            scored.append((composite, rank_pos, ext))

        # Sort descending by composite score, ascending by rank_pos as tie-breaker
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]

    def _generate_cluster_label(self, rep_extractions: List[PaperExtraction]) -> str:
        """
        Generates a 3-6 word cluster label using LLM given representative members.
        """
        rep_texts = "\n".join(
            [
                f"- [{e.public_paper_ref}] Method: {e.method or 'N/A'}, Approach: {e.approach_type or 'N/A'}"
                for e in rep_extractions
            ]
        )

        system_prompt = load_prompt("synthesis/cluster_labeling_system.txt")
        user_prompt_template = load_prompt("synthesis/cluster_labeling_user.txt")
        user_prompt = user_prompt_template.format(representative_texts=rep_texts)

        try:
            label = self.llm_provider.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.0,
            ).strip()

            # Strip quotation marks or trailing periods if present
            label = label.strip('"\'` .')
            return label if label else "Methodological Cluster"
        except Exception as exc:
            logger.warning(f"LLM cluster labeling failed ({exc}). Falling back to default label.")
            return "Methodological Cluster"
