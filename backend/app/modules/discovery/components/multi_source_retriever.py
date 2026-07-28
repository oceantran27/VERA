"""
Multi-source retriever for Layer 1.

Primary Source: Semantic Scholar API (semantic_scholar)
Fallback Source: arXiv API (arxiv)
OpenAlex is strictly excluded from Layer 1 scope per Override #2.
Enforces a hard cap of maximum 10 papers per sub-query per Override #6.
"""
import logging
from typing import Any, Dict, List, Optional

from app.config import settings
from app.infrastructure.external_apis.semantic_scholar_client import SemanticScholarClient
from app.modules.discovery.components.arxiv_retriever import ArxivRetriever

logger = logging.getLogger(__name__)


class MultiSourceRetriever:
    """
    Coordinates multi-source candidate paper retrieval for Layer 1.
    Primary: Semantic Scholar API
    Fallback: arXiv API (triggered on failure or insufficient primary results)
    Hard cap: max 10 papers per sub-query
    """

    SUBQUERY_HARD_CAP = 10

    def __init__(
        self,
        semantic_scholar_client: Optional[SemanticScholarClient] = None,
        arxiv_retriever: Optional[ArxivRetriever] = None,
    ) -> None:
        api_key = getattr(settings, "SEMANTIC_SCHOLAR_API_KEY", "")
        self.scholar_client = semantic_scholar_client or SemanticScholarClient(api_key=api_key)
        self.arxiv_retriever = arxiv_retriever or ArxivRetriever()

    async def retrieve_for_subquery(
        self,
        query_id: str,
        query_text: str,
        limit: int = SUBQUERY_HARD_CAP,
    ) -> List[Dict[str, Any]]:
        """
        Execute multi-source retrieval for one sub-query.

        :param query_id: Logical identifier for the sub-query (e.g. 'Q1').
        :param query_text: Cleaned sub-query text.
        :param limit: Maximum candidates to return (hard cap = 10).
        :return: List of candidate paper dicts (max 10).
        """
        hard_cap = min(limit, self.SUBQUERY_HARD_CAP)
        candidates: List[Dict[str, Any]] = []

        # 1. Primary Retrieval: Semantic Scholar API
        print(f"[multi_source_retriever] [{query_id}] Fetching primary candidates from Semantic Scholar...")
        scholar_results: List[Dict[str, Any]] = []
        try:
            scholar_results = await self.scholar_client.search_papers_async(
                query=query_text, limit=hard_cap
            )
            for rank, item in enumerate(scholar_results, start=1):
                item["source_rank"] = rank
                item["matched_query_ids"] = [query_id]
                item["retrieval_mode"] = "SEMANTIC_SCHOLAR"
                candidates.append(item)
            print(f"[multi_source_retriever]   -> [{query_id}] Semantic Scholar returned {len(scholar_results)} candidate(s).")
        except Exception as exc:
            logger.warning(f"[{query_id}] Primary source (Semantic Scholar) failed: {exc}")

        # 2. Fallback Retrieval: arXiv API (if Primary failed or returned < hard_cap)
        if len(candidates) < hard_cap:
            needed = hard_cap - len(candidates)
            print(f"[multi_source_retriever]   -> [{query_id}] Primary yielded {len(candidates)}/{hard_cap}; triggering arXiv fallback for up to {needed} paper(s)...")
            try:
                arxiv_results = await self.arxiv_retriever.retrieve(
                    query_id=query_id,
                    query_text=query_text,
                    limit=needed,
                )
                start_rank = len(candidates) + 1
                for offset, item in enumerate(arxiv_results):
                    item["source_rank"] = start_rank + offset
                    item["retrieval_mode"] = "ARXIV_API"
                    candidates.append(item)
                print(f"[multi_source_retriever]   -> [{query_id}] arXiv fallback returned {len(arxiv_results)} candidate(s).")
            except Exception as exc:
                logger.error(f"[{query_id}] Fallback source (arXiv) failed: {exc}")

        # 3. Enforce hard cap limit
        return candidates[:hard_cap]

