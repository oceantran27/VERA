"""
Orchestrator for Layer 1: Discovery.
Chains Step 0 through Step 5 to retrieve and rank relevant paper candidates.
"""
from typing import List, Dict, Any
from app.shared.schemas.paper_metadata import PaperMetadata

from app.modules.discovery.components.query_decomposer import QueryDecomposer
from app.modules.discovery.components.multi_source_retriever import MultiSourceRetriever
from app.modules.discovery.components.metadata_provenance_cacher import MetadataProvenanceCacher
from app.modules.discovery.components.fulltext_availability_checker import FulltextAvailabilityChecker
from app.modules.discovery.components.relevance_ranker import RelevanceRanker
from app.modules.discovery.components.paper_classifier import PaperClassifier


class DiscoveryOrchestrator:
    """
    Coordinates query decomposition, search, caching, ranking, and classification.
    """
    def __init__(self):
        self.decomposer = QueryDecomposer()
        self.retriever = MultiSourceRetriever()
        self.cacher = MetadataProvenanceCacher()
        self.checker = FulltextAvailabilityChecker()
        self.ranker = RelevanceRanker()
        self.classifier = PaperClassifier()

    async def run(self, query: str) -> List[PaperMetadata]:
        """
        Executes the Layer 1 discovery pipeline.
        """
        # Step 0: query_decomposer
        queries = self.decomposer.decompose(query)
        
        # Step 1: multi_source_retriever
        raw_papers = self.retriever.retrieve(queries)
        
        # Step 2: metadata_provenance_cacher
        papers = self.cacher.process_and_cache(raw_papers)
        
        # Step 3: fulltext_availability_checker
        papers = self.checker.check_availability(papers)
        
        # Step 4: relevance_ranker
        papers = self.ranker.rank(query, papers)
        
        # Step 5: paper_classifier (optional)
        papers = self.classifier.classify(papers)
        
        return papers

