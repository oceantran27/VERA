"""
Layer 1 discovery service scaffold.

This service is the monolith orchestration boundary for the Paper Discovery
Agent. It will coordinate request validation, query generation, arXiv
retrieval, DOI deduplication, ranking, and persistence.

It intentionally contains no business logic yet.
"""
from __future__ import annotations

from app.modules.discovery.components.arxiv_retriever import ArxivRetriever
from app.modules.discovery.components.candidate_consolidator import CandidateConsolidator
from app.modules.discovery.components.doi_normalizer import DoiNormalizer
from app.modules.discovery.components.metadata_normalizer import MetadataNormalizer
from app.modules.discovery.components.query_decomposer import QueryDecomposer
from app.modules.discovery.components.relevance_ranker import RelevanceRanker
from app.modules.discovery.repository import DiscoveryRepository


class Layer1DiscoveryService:
    """
    Coordinates the Layer 1 workflow.

    Does not own HTTP routing, SQLAlchemy models, or source-specific clients.
    """

    def __init__(
        self,
        repository: DiscoveryRepository | None = None,
        query_decomposer: QueryDecomposer | None = None,
        arxiv_retriever: ArxivRetriever | None = None,
        doi_normalizer: DoiNormalizer | None = None,
        metadata_normalizer: MetadataNormalizer | None = None,
        candidate_consolidator: CandidateConsolidator | None = None,
        relevance_ranker: RelevanceRanker | None = None,
    ) -> None:
        self.repository = repository or DiscoveryRepository()
        self.query_decomposer = query_decomposer or QueryDecomposer()
        self.arxiv_retriever = arxiv_retriever or ArxivRetriever()
        self.doi_normalizer = doi_normalizer or DoiNormalizer()
        self.metadata_normalizer = metadata_normalizer or MetadataNormalizer()
        self.candidate_consolidator = candidate_consolidator or CandidateConsolidator()
        self.relevance_ranker = relevance_ranker or RelevanceRanker()

    async def create_discovery_run(self, request):
        """Placeholder for the full discovery workflow."""
        raise NotImplementedError(
            "Layer 1 discovery workflow is scaffold-only and has no business logic yet."
        )

    async def get_discovery_run(self, discovery_run_id):
        """Placeholder for discovery-run retrieval."""
        raise NotImplementedError("Discovery run retrieval is not implemented yet.")

    async def get_paper_by_doi(self, doi):
        """Placeholder for stored paper lookup."""
        raise NotImplementedError("Stored paper lookup is not implemented yet.")


# Legacy-compatible alias for older imports. Not used by the new endpoints.
DiscoveryOrchestrator = Layer1DiscoveryService
