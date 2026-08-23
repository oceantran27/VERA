"""
Layer 1: Discovery Module.
Converts a research question into sub-queries, executes multi-source retrieval,
normalizes DOI metadata, deduplicates papers, and performs multi-factor relevance ranking.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import LLMClient
from vera.prompts import QUERY_DECOMPOSITION_SYSTEM
from vera.schemas import (
    DiscoveryPaperResponse,
    DiscoveryQueryResponse,
    DiscoveryRunResponse,
    DiscoveryRunStatus,
    QueryRetrievalStatus,
    RetrievalMode,
)
from vera.search import ArxivClient, SemanticScholarClient

logger = logging.getLogger(__name__)

DOI_PREFIX = "10."
ARXIV_DOI_PREFIX = "10.48550/arxiv."


def normalize_doi(
    raw_doi: Optional[str] = None, arxiv_id: Optional[str] = None
) -> Optional[str]:
    """
    Normalize raw DOI strings or arXiv identifiers into a canonical format.
    """
    if raw_doi:
        doi = raw_doi.strip()
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
        doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE).strip()
        if doi.startswith(DOI_PREFIX):
            return doi

    if arxiv_id:
        clean_id = arxiv_id.strip()
        clean_id = re.sub(r"^arxiv:\s*", "", clean_id, flags=re.IGNORECASE)
        clean_id = clean_id.split("/abs/")[-1] if "/abs/" in clean_id else clean_id
        clean_id = re.sub(r"v\d+$", "", clean_id)
        if clean_id:
            return f"{ARXIV_DOI_PREFIX}{clean_id.lower()}"

    return None


def normalize_metadata(candidate: Dict[str, Any], canonical_doi: str) -> Dict[str, Any]:
    """
    Normalize raw paper metadata fields for consistent downstream consumption.
    """
    title = " ".join((candidate.get("title") or "Untitled").split()).strip()
    abstract = " ".join((candidate.get("abstract") or "").split()).strip()
    published_date = candidate.get("published_date")
    if published_date and len(published_date) >= 4:
        published_date = published_date[:10]

    authors = candidate.get("authors") or []
    cleaned_authors = [a.strip() for a in authors if isinstance(a, str) and a.strip()]

    return {
        "doi": canonical_doi,
        "title": title,
        "abstract": abstract,
        "authors": cleaned_authors,
        "published_date": published_date,
        "citation_count": candidate.get("citation_count") or 0,
        "entry_url": candidate.get("entry_url") or f"https://doi.org/{canonical_doi}",
        "primary_category": candidate.get("primary_category"),
        "categories": candidate.get("categories") or [],
        "source": candidate.get("source", "unknown"),
        "matched_query_ids": candidate.get("matched_query_ids") or [],
    }


def consolidate_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate candidates by canonical DOI while preserving merged metadata.
    """
    by_doi: Dict[str, Dict[str, Any]] = {}
    for item in candidates:
        doi = item["doi"]
        if doi not in by_doi:
            by_doi[doi] = item.copy()
        else:
            existing = by_doi[doi]
            existing_queries = set(existing.get("matched_query_ids", []))
            new_queries = set(item.get("matched_query_ids", []))
            existing["matched_query_ids"] = list(existing_queries.union(new_queries))

            if not existing.get("abstract") and item.get("abstract"):
                existing["abstract"] = item["abstract"]

            existing["citation_count"] = max(
                existing.get("citation_count", 0), item.get("citation_count", 0)
            )

    return list(by_doi.values())


def decompose_query(
    research_question: str, llm_client: Optional[LLMClient] = None
) -> List[str]:
    """
    Decompose a research question into up to 3 sub-queries using LLM.
    """
    normalized_q = research_question.strip()
    if not normalized_q:
        return []

    client = llm_client or LLMClient()
    try:
        result = client.generate_json(
            prompt=f"Research Question: {normalized_q}",
            system_prompt=QUERY_DECOMPOSITION_SYSTEM,
            temperature=0.0,
        )
        sub_queries = result.get("sub_queries") or []
        if isinstance(sub_queries, list) and sub_queries:
            cleaned = [
                q.strip() for q in sub_queries if isinstance(q, str) and q.strip()
            ]
            if cleaned:
                return cleaned[:3]
    except Exception as e:
        logger.warning(
            f"LLM query decomposition failed, falling back to original query: {e}"
        )

    return [normalized_q][:3]


def rank_candidates(
    research_question: str,
    candidates: List[Dict[str, Any]],
    embedding_client: Optional[EmbeddingClient] = None,
    max_papers: int = 3,
) -> List[Dict[str, Any]]:
    """
    Compute multi-factor relevance ranking for candidate papers.

    Formula:
        S_final = 0.6 * S_semantic + 0.2 * S_citation + 0.2 * S_recency

    Parameters
    ----------
    research_question : str
        The user's research query.
    candidates : List[Dict[str, Any]]
        List of candidate paper dictionaries.
    embedding_client : Optional[EmbeddingClient]
        Client to generate embeddings.
    max_papers : int, default=3
        Maximum number of top-ranked papers to return.

    Returns
    -------
    List[Dict[str, Any]]
        Top-k ranked candidate dictionaries with relevance scores.
    """
    if not candidates:
        return []

    client = embedding_client or EmbeddingClient()
    q_emb = client.get_embedding(research_question, is_query=True)
    texts = [f"{c.get('title', '')}. {c.get('abstract', '')}" for c in candidates]
    doc_embs = client.get_embeddings(texts)

    current_year = datetime.now(timezone.utc).year
    max_citations = max([c.get("citation_count", 0) for c in candidates] + [1])
    max_citation_log = math.log1p(max_citations) or 1.0

    ranked_items: List[Tuple[float, Dict[str, Any]]] = []

    for idx, candidate in enumerate(candidates):
        # 1. Semantic score
        if q_emb and doc_embs and idx < len(doc_embs) and doc_embs[idx]:
            s_semantic = max(0.0, cosine_similarity(q_emb, doc_embs[idx]))
        else:
            s_semantic = 0.5

        # 2. Citation score (log normalized)
        citations = candidate.get("citation_count", 0)
        s_citation = min(1.0, math.log1p(citations) / max_citation_log)

        # 3. Recency score (exponential decay over publication years)
        pub_date = candidate.get("published_date")
        pub_year = current_year
        if pub_date:
            try:
                pub_year = int(pub_date[:4])
            except (ValueError, TypeError):
                pub_year = current_year
        years_ago = max(0, current_year - pub_year)
        s_recency = math.exp(-0.1 * years_ago)

        s_final = round(0.6 * s_semantic + 0.2 * s_citation + 0.2 * s_recency, 4)

        scored_item = candidate.copy()
        scored_item["relevance_score"] = s_final
        scored_item["score_input_basis"] = {
            "semantic_score": round(s_semantic, 4),
            "citation_score": round(s_citation, 4),
            "recency_score": round(s_recency, 4),
        }
        ranked_items.append((s_final, scored_item))

    # Sort descending by final score
    ranked_items.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in ranked_items[:max_papers]]


# Backward-compatibility shims for legacy callers / tests
class DoiNormalizer:
    @staticmethod
    def normalize(
        raw_doi: Optional[str] = None, arxiv_id: Optional[str] = None
    ) -> Optional[str]:
        return normalize_doi(raw_doi=raw_doi, arxiv_id=arxiv_id)


class MetadataNormalizer:
    @staticmethod
    def normalize(candidate: Dict[str, Any], canonical_doi: str) -> Dict[str, Any]:
        return normalize_metadata(candidate, canonical_doi)


class CandidateConsolidator:
    @staticmethod
    def consolidate(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return consolidate_candidates(candidates)


class RelevanceRanker:
    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        self.embedding_client = embedding_client

    def rank(
        self,
        research_question: str,
        candidates: List[Dict[str, Any]],
        max_papers: int = 3,
    ) -> List[Dict[str, Any]]:
        return rank_candidates(
            research_question=research_question,
            candidates=candidates,
            embedding_client=self.embedding_client,
            max_papers=max_papers,
        )


class QueryDecomposer:
    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def decompose(self, research_question: str) -> List[str]:
        return decompose_query(
            research_question=research_question, llm_client=self.llm_client
        )


class DiscoveryService:
    """
    Layer 1 Discovery Service.
    Orchestrates Query Decomposition -> Multi-source Retrieval -> Normalization -> Consolidation -> Ranking.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        semantic_scholar_client: Optional[SemanticScholarClient] = None,
        arxiv_client: Optional[ArxivClient] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.semantic_scholar_client = (
            semantic_scholar_client or SemanticScholarClient()
        )
        self.arxiv_client = arxiv_client or ArxivClient()

    async def run(
        self,
        research_question: str,
        max_papers: int = 3,
    ) -> DiscoveryRunResponse:
        """
        Execute discovery run for a research question.
        """
        run_id = f"DR-{uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc)
        normalized_q = " ".join((research_question or "").split()).strip()

        if not normalized_q:
            return DiscoveryRunResponse(
                discovery_run_id=run_id,
                status=DiscoveryRunStatus.FAILED,
                research_question="",
                error={
                    "code": "INVALID_QUERY",
                    "message": "Research question cannot be empty.",
                },
                created_at=created_at,
                completed_at=datetime.now(timezone.utc),
            )

        # 1. Query Decomposition (up to 3 subqueries)
        sub_queries = decompose_query(normalized_q, llm_client=self.llm_client)

        # 2. Multi-source Retrieval (Semantic Scholar primary + arXiv fallback)
        raw_candidates: List[Dict[str, Any]] = []
        query_responses: List[DiscoveryQueryResponse] = []

        for idx, sub_q in enumerate(sub_queries, start=1):
            q_id = f"Q{idx}"
            s2_papers = await self.semantic_scholar_client.search_papers_async(
                sub_q, limit=10
            )
            if s2_papers:
                for p in s2_papers:
                    p["matched_query_ids"] = [q_id]
                raw_candidates.extend(s2_papers)
                query_responses.append(
                    DiscoveryQueryResponse(
                        query_id=q_id,
                        query_text=sub_q,
                        retrieval_status=QueryRetrievalStatus.COMPLETED,
                        retrieved_count=len(s2_papers),
                    )
                )
            else:
                # Fallback to arXiv
                arxiv_papers = await self.arxiv_client.search_papers_async(
                    sub_q, limit=10
                )
                for p in arxiv_papers:
                    p["matched_query_ids"] = [q_id]
                raw_candidates.extend(arxiv_papers)
                query_responses.append(
                    DiscoveryQueryResponse(
                        query_id=q_id,
                        query_text=sub_q,
                        retrieval_status=(
                            QueryRetrievalStatus.COMPLETED
                            if arxiv_papers
                            else QueryRetrievalStatus.COMPLETED_EMPTY
                        ),
                        retrieved_count=len(arxiv_papers),
                    )
                )

        # 3. DOI & Metadata Normalization
        normalized_candidates: List[Dict[str, Any]] = []
        for candidate in raw_candidates:
            doi = normalize_doi(
                raw_doi=candidate.get("explicit_doi") or candidate.get("doi"),
                arxiv_id=candidate.get("arxiv_id"),
            )
            if not doi:
                continue
            cleaned = normalize_metadata(candidate, canonical_doi=doi)
            cleaned["retrieval_mode"] = candidate.get(
                "retrieval_mode", "SEMANTIC_SCHOLAR"
            )
            normalized_candidates.append(cleaned)

        # 4. Candidate Consolidation
        consolidated = consolidate_candidates(normalized_candidates)

        # 5. Relevance Ranking
        ranked = rank_candidates(
            research_question=normalized_q,
            candidates=consolidated,
            embedding_client=self.embedding_client,
            max_papers=max_papers,
        )

        paper_responses: List[DiscoveryPaperResponse] = []
        for item in ranked:
            mode_str = item.get("retrieval_mode", "SEMANTIC_SCHOLAR")
            mode_enum = (
                RetrievalMode.SEMANTIC_SCHOLAR
                if mode_str == "SEMANTIC_SCHOLAR"
                else RetrievalMode.ARXIV_API
            )
            paper_responses.append(
                DiscoveryPaperResponse(
                    doi=item["doi"],
                    title=item["title"],
                    authors=item["authors"],
                    abstract=item["abstract"],
                    published_date=item["published_date"],
                    entry_url=item["entry_url"],
                    citation_count=item.get("citation_count", 0),
                    relevance_score=item.get("relevance_score", 0.0),
                    score_input_basis=item.get("score_input_basis", {}),
                    matched_query_ids=item.get("matched_query_ids", []),
                    retrieval_modes=[mode_enum],
                )
            )

        status = (
            DiscoveryRunStatus.COMPLETED
            if paper_responses
            else DiscoveryRunStatus.COMPLETED_WITH_WARNINGS
        )

        return DiscoveryRunResponse(
            discovery_run_id=run_id,
            status=status,
            research_question=normalized_q,
            queries=query_responses,
            papers=paper_responses,
            total_papers=len(paper_responses),
            warnings=[],
            created_at=created_at,
            completed_at=datetime.now(timezone.utc),
        )
