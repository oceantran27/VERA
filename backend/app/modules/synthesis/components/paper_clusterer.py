"""
Phase A: Paper Clusterer (Raw-Abstract Thematic Clusterer).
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
        raw_papers: Optional[List[PaperInputSchema]] = None,
        extractions: Optional[List[PaperExtraction]] = None,
    ) -> List[ExtractionCluster]:
        """
        Main entry point for grouping & clustering papers.
        Phase A: Operates directly on raw papers (title + abstract) before extraction.
        """
        if raw_papers:
            return self._cluster_raw_papers(raw_papers)
        elif extractions:
            return self._cluster_extractions_legacy(extractions)
        return []

    def _cluster_raw_papers(
        self,
        raw_papers: List[PaperInputSchema],
    ) -> List[ExtractionCluster]:
        """
        Phase A: Raw-Abstract Thematic Clustering over title + abstract text using BGE v1.5.
        Does not depend on approach_type or extraction fields.
        """
        if not raw_papers:
            return []

        eligible_papers: List[PaperInputSchema] = []
        ungrouped_papers: List[PaperInputSchema] = []

        for p in raw_papers:
            if p.abstract and p.abstract.strip():
                eligible_papers.append(p)
            else:
                ungrouped_papers.append(p)

        # Short-circuit check: Fewer than 3 eligible papers total
        if len(eligible_papers) < 3:
            logger.info(
                f"Fewer than 3 papers with valid abstract ({len(eligible_papers)}). Short-circuiting to single '{self.UNGROUPED_LABEL}' cluster."
            )
            all_members = [
                ExtractionClusterMember(
                    paper_doi=p.paper_doi,
                    public_paper_ref=p.public_paper_ref or "P1",
                    is_boundary_case=False,
                )
                for p in raw_papers
            ]
            return [
                ExtractionCluster(
                    cluster_label=self.UNGROUPED_LABEL,
                    cluster_order=1,
                    members=all_members,
                    schema_used="generic",
                )
            ]

        # Phase A: Embed concatenated "title + abstract"
        texts_to_embed = [
            f"{p.title}. {p.abstract.strip()}".strip()
            for p in eligible_papers
        ]
        logger.info(f"Batch embedding {len(texts_to_embed)} raw paper title+abstract text(s)...")
        embeddings = self.embedding_provider.encode_passages(texts_to_embed)

        # HDBSCAN clustering (metric="cosine")
        hdbscan = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=self.CLUSTER_SELECTION_EPSILON,
            metric="cosine",
        )
        labels = hdbscan.fit_predict(embeddings)

        clusters_map: Dict[int, List[int]] = {}
        noise_indices: List[int] = []

        for idx, label in enumerate(labels):
            if label == -1:
                noise_indices.append(idx)
            else:
                if label not in clusters_map:
                    clusters_map[label] = []
                clusters_map[label].append(idx)

        # Boundary Cases Detection
        cluster_centroids: Dict[int, np.ndarray] = {}
        for label, idx_list in clusters_map.items():
            cluster_vecs = embeddings[idx_list]
            mean_vec = np.mean(cluster_vecs, axis=0)
            norm = np.linalg.norm(mean_vec)
            cluster_centroids[label] = mean_vec / (norm if norm != 0 else 1e-9)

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
                p = eligible_papers[idx]
                boundary_assignments[label].add(p.paper_doi)
                boundary_assignments[second_best_cluster].add(p.paper_doi)

        final_clusters: List[ExtractionCluster] = []
        cluster_order_counter = 1

        for label in sorted(clusters_map.keys()):
            idx_list = clusters_map[label]
            cluster_member_papers = [eligible_papers[i] for i in idx_list]

            rep_members = self._select_representative_papers(cluster_member_papers)
            cluster_label_text = self._generate_cluster_label_raw(rep_members)

            cluster_members: List[ExtractionClusterMember] = []
            seen_dois = set()

            for p in cluster_member_papers:
                is_boundary = p.paper_doi in boundary_assignments[label]
                cluster_members.append(
                    ExtractionClusterMember(
                        paper_doi=p.paper_doi,
                        public_paper_ref=p.public_paper_ref or "P1",
                        is_boundary_case=is_boundary,
                    )
                )
                seen_dois.add(p.paper_doi)

            for idx in range(len(eligible_papers)):
                p = eligible_papers[idx]
                if p.paper_doi not in seen_dois and p.paper_doi in boundary_assignments[label]:
                    cluster_members.append(
                        ExtractionClusterMember(
                            paper_doi=p.paper_doi,
                            public_paper_ref=p.public_paper_ref or "P1",
                            is_boundary_case=True,
                        )
                    )
                    seen_dois.add(p.paper_doi)

            final_clusters.append(
                ExtractionCluster(
                    cluster_label=cluster_label_text,
                    cluster_order=cluster_order_counter,
                    members=cluster_members,
                    schema_used="generic",
                )
            )
            cluster_order_counter += 1

        ungrouped_members: List[ExtractionClusterMember] = []
        for i in noise_indices:
            p = eligible_papers[i]
            ungrouped_members.append(
                ExtractionClusterMember(
                    paper_doi=p.paper_doi,
                    public_paper_ref=p.public_paper_ref or "P1",
                    is_boundary_case=False,
                )
            )
        for p in ungrouped_papers:
            ungrouped_members.append(
                ExtractionClusterMember(
                    paper_doi=p.paper_doi,
                    public_paper_ref=p.public_paper_ref or "P1",
                    is_boundary_case=False,
                )
            )

        if ungrouped_members:
            final_clusters.append(
                ExtractionCluster(
                    cluster_label=self.UNGROUPED_LABEL,
                    cluster_order=cluster_order_counter,
                    members=ungrouped_members,
                    schema_used="generic",
                )
            )

        return final_clusters

    def _cluster_extractions_legacy(
        self,
        extractions: List[PaperExtraction],
    ) -> List[ExtractionCluster]:
        """
        Legacy clustering method over extracted method + approach_type for backward compatibility.
        """
        eligible_extractions = [e for e in extractions if e.approach_type and e.approach_type.strip()]
        ungrouped_extractions = [e for e in extractions if not (e.approach_type and e.approach_type.strip())]

        if len(eligible_extractions) < 3:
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
                    schema_used="generic",
                )
            ]

        texts_to_embed = [
            f"{(ext.method or '').strip()} {(ext.approach_type or '').strip()}".strip()
            for ext in eligible_extractions
        ]
        embeddings = self.embedding_provider.encode_passages(texts_to_embed)

        hdbscan = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=self.CLUSTER_SELECTION_EPSILON,
            metric="cosine",
        )
        labels = hdbscan.fit_predict(embeddings)

        clusters_map: Dict[int, List[int]] = {}
        noise_indices: List[int] = []

        for idx, label in enumerate(labels):
            if label == -1:
                noise_indices.append(idx)
            else:
                clusters_map.setdefault(label, []).append(idx)

        final_clusters: List[ExtractionCluster] = []
        cluster_order_counter = 1

        for label in sorted(clusters_map.keys()):
            idx_list = clusters_map[label]
            cluster_member_extractions = [eligible_extractions[i] for i in idx_list]
            cluster_members = [
                ExtractionClusterMember(
                    paper_doi=e.paper_doi,
                    public_paper_ref=e.public_paper_ref,
                    is_boundary_case=False,
                )
                for e in cluster_member_extractions
            ]

            final_clusters.append(
                ExtractionCluster(
                    cluster_label=f"Cluster {cluster_order_counter}",
                    cluster_order=cluster_order_counter,
                    members=cluster_members,
                    schema_used="generic",
                )
            )
            cluster_order_counter += 1

        ungrouped_members = [
            ExtractionClusterMember(
                paper_doi=e.paper_doi,
                public_paper_ref=e.public_paper_ref,
                is_boundary_case=False,
            )
            for e in [eligible_extractions[i] for i in noise_indices] + ungrouped_extractions
        ]
        if ungrouped_members:
            final_clusters.append(
                ExtractionCluster(
                    cluster_label=self.UNGROUPED_LABEL,
                    cluster_order=cluster_order_counter,
                    members=ungrouped_members,
                    schema_used="generic",
                )
            )

        return final_clusters

    def _select_representative_papers(
        self,
        papers: List[PaperInputSchema],
        top_k: int = 5,
    ) -> List[PaperInputSchema]:
        """
        Selects top_k representative papers using recency and citation scoring.
        Formula: 0.5 * recency_score + 0.5 * citation_score (tie-breaker: Layer 1 rank_position).
        """
        if len(papers) <= top_k:
            return papers

        max_citations = max([p.citation_count or 0 for p in papers] + [1])
        current_year = datetime.now(timezone.utc).year

        scored: List[Tuple[float, int, PaperInputSchema]] = []

        for p in papers:
            cit_count = max(0, p.citation_count or 0)
            s_citation = float(np.log(1 + cit_count) / np.log(1 + max(1, max_citations)))
            s_citation = max(0.0, min(1.0, s_citation))

            s_recency = 0.5
            if p.published_date:
                try:
                    pub_year = int(str(p.published_date)[:4])
                    age_years = max(0, current_year - pub_year)
                    s_recency = max(0.0, 1.0 - (age_years / 15.0))
                except (ValueError, TypeError):
                    s_recency = 0.5

            composite = 0.5 * s_recency + 0.5 * s_citation
            rank_pos = p.rank_position if p.rank_position is not None else 999
            scored.append((composite, rank_pos, p))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]

    def _generate_cluster_label_raw(self, rep_papers: List[PaperInputSchema]) -> str:
        """
        Generates a 3-6 word cluster label using LLM given representative raw papers.
        """
        rep_texts = "\n".join(
            [
                f"- [{p.public_paper_ref or 'P'}] Title: {p.title}\n  Abstract: {(p.abstract or 'N/A')[:300]}"
                for p in rep_papers
            ]
        )

        system_prompt = load_prompt("synthesis/cluster_labeling_raw_system.txt")
        user_prompt_template = load_prompt("synthesis/cluster_labeling_raw_user.txt")
        user_prompt = user_prompt_template.format(representative_texts=rep_texts)

        try:
            label = self.llm_provider.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.0,
            ).strip()

            label = label.strip('"\'` .')
            return label if label else "Thematic Cluster"
        except Exception as exc:
            logger.warning(f"LLM cluster labeling failed ({exc}). Falling back to default label.")
            return "Thematic Cluster"

