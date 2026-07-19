import logging
from typing import Any, Dict, List, Optional
import numpy as np

from app.modules.discovery.components.embedding_provider import (
    BaseEmbeddingProvider,
    EmbeddingProviderFactory,
)
from app.modules.discovery.schemas import ScoreInputBasis

logger = logging.getLogger(__name__)


class RelevanceRanker:
    """
    Semantic relevance ranker using abstract EmbeddingProvider strategies
    (e.g., 'BAAI/bge-base-en-v1.5' or 'all-mpnet-base-v2') and in-memory cosine similarity.
    """

    DEFAULT_MODEL_NAME = "BAAI/bge-base-en-v1.5"

    def __init__(
        self,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """
        Initialize RelevanceRanker with a selected embedding strategy.

        :param embedding_provider: Explicit BaseEmbeddingProvider strategy instance.
        :param model_name: Model name string resolved via EmbeddingProviderFactory if provider is None.
        """
        self.provider = embedding_provider or EmbeddingProviderFactory.get_provider(model_name)

    def rank(
        self,
        research_question: str,
        candidates: List[Dict[str, Any]],
        max_papers: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Rank candidate papers against the original research question using semantic embedding similarity.

        :param research_question: Original research question string.
        :param candidates: Consolidated paper candidates list.
        :param max_papers: Maximum number of papers to return (default: 3).
        :return: Top N candidate papers sorted descending by relevance score.
        """
        limit = max_papers if max_papers and max_papers > 0 else 3

        if not candidates:
            logger.info("No candidates provided to RelevanceRanker.")
            return []

        # Step 1: Embed original research question via provider strategy
        print(f"[relevance_ranker] Provider ({self.provider.model_name}) encoding query: '{research_question}'")
        query_vector = self.provider.encode_query(research_question)

        # Step 2: Prepare and batch encode candidate paper abstracts/titles
        texts_to_encode: List[str] = []
        input_bases: List[ScoreInputBasis] = []

        for candidate in candidates:
            abstract = candidate.get("abstract")
            if abstract and abstract.strip():
                texts_to_encode.append(abstract.strip())
                input_bases.append(ScoreInputBasis.TITLE_AND_ABSTRACT)
            else:
                title = candidate.get("title", "")
                texts_to_encode.append(title.strip())
                input_bases.append(ScoreInputBasis.TITLE_ONLY)

        print(f"[relevance_ranker] Provider ({self.provider.model_name}) batch encoding {len(texts_to_encode)} passage(s)...")
        paper_vectors = self.provider.encode_passages(texts_to_encode)

        # Step 3: Compute Cosine Similarity for each paper vector against query vector
        # Formula: cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)
        query_norm = np.linalg.norm(query_vector)
        paper_norms = np.linalg.norm(paper_vectors, axis=1)

        # Avoid division by zero
        safe_paper_norms = np.where(paper_norms == 0, 1e-9, paper_norms)
        safe_query_norm = query_norm if query_norm != 0 else 1e-9

        dot_products = np.dot(paper_vectors, query_vector)
        similarities = dot_products / (safe_paper_norms * safe_query_norm)

        # Step 4: Attach relevance scores to candidates
        scored_candidates: List[Dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            raw_sim = float(similarities[index])
            # Clamp similarity to [0.0, 1.0] for clean presentation
            relevance_score = round(max(0.0, min(1.0, raw_sim)), 4)

            scored_item = dict(candidate)
            scored_item["relevance_score"] = relevance_score
            scored_item["score_input_basis"] = input_bases[index]
            scored_candidates.append(scored_item)

            print(
                f"[relevance_ranker] Paper '{candidate.get('title', '')[:50]}...' -> Relevance Score: {relevance_score}"
            )

        # Step 5: Sort candidates descending by relevance_score and slice top N
        scored_candidates.sort(key=lambda item: item["relevance_score"], reverse=True)
        top_ranked = scored_candidates[:limit]

        logger.info(
            f"Semantic ranker ({self.provider.model_name}) sorted {len(scored_candidates)} candidates; selected top {len(top_ranked)} (limit={limit})."
        )
        return top_ranked



