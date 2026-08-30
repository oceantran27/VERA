"""
SearchAgent for VERA.
Executes query decomposition, concurrent multi-source literature retrieval (Semantic Scholar + arXiv),
canonical DOI normalization, candidate deduplication, and hybrid 3-factor relevance ranking.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import LLMClient
from vera.prompts import QUERY_DECOMPOSITION_SYSTEM
from vera.schemas import Paper, SearchResults, StatusEvent
from vera.search import ArxivClient, SemanticScholarClient

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]

DOI_PREFIX = "10."
ARXIV_DOI_PREFIX = "10.48550/arxiv."
CANDIDATE_LIMIT_PER_SOURCE = 5
MIN_ABSTRACT_LENGTH = 30
ARXIV_PACING_DELAY_SECONDS = 2.0
SEMANTIC_SCHOLAR_PACING_DELAY_SECONDS = 0.5


def normalize_doi(
    raw_doi: Optional[str] = None, arxiv_id: Optional[str] = None
) -> Optional[str]:
    """
    Normalize raw DOI strings or arXiv identifiers into canonical format.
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

    year = None
    if published_date and len(published_date) >= 4:
        try:
            year = int(published_date[:4])
        except (ValueError, TypeError):
            year = None

    paper_id = (
        candidate.get("paper_id")
        or candidate.get("id")
        or canonical_doi.replace("/", "_")
    )

    return {
        "id": str(paper_id),
        "doi": canonical_doi,
        "title": title,
        "abstract": abstract,
        "authors": cleaned_authors,
        "published_date": published_date,
        "year": year,
        "citation_count": candidate.get("citation_count") or 0,
        "url": candidate.get("entry_url")
        or candidate.get("url")
        or f"https://doi.org/{canonical_doi}",
        "source": candidate.get("source", "semantic_scholar"),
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

            if not existing.get("abstract") or len(existing["abstract"]) < len(
                item.get("abstract") or ""
            ):
                existing["abstract"] = item.get("abstract") or existing.get("abstract")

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
            f"Query decomposition failed, falling back to original query: {e}"
        )

    return [normalized_q][:3]


def rank_candidates(
    research_question: str,
    candidates: List[Dict[str, Any]],
    embedding_client: Optional[EmbeddingClient] = None,
    max_papers: int = 10,
) -> List[Paper]:
    """
    Rank candidate papers via a hybrid 3-factor score:
    Score = 0.6 * SemanticSimilarity + 0.2 * CitationScore + 0.2 * RecencyScore.
    """
    if not candidates:
        return []

    client = embedding_client or EmbeddingClient()
    current_year = datetime.now(timezone.utc).year

    # 1. Semantic embeddings
    query_vec = client.get_embedding(research_question, is_query=True)
    doc_texts = [f"{c.get('title', '')}. {c.get('abstract', '')}" for c in candidates]
    doc_vecs = client.get_embeddings(doc_texts)

    # 2. Maximum citations for log-normalization
    max_citations = max([int(c.get("citation_count") or 0) for c in candidates] or [1])
    max_citations = max(max_citations, 1)

    ranked_items: List[Tuple[float, Paper]] = []

    for idx, candidate in enumerate(candidates):
        # Semantic Score (Cosine similarity)
        doc_vec = doc_vecs[idx] if idx < len(doc_vecs) else []
        s_semantic = (
            max(0.0, cosine_similarity(query_vec, doc_vec))
            if query_vec and doc_vec
            else 0.5
        )

        # Citation Score (Logarithmic scaling)
        citations = int(candidate.get("citation_count") or 0)
        s_citation = math.log1p(citations) / math.log1p(max_citations)
        s_citation = min(max(s_citation, 0.0), 1.0)

        # Recency Score (Linear decay over 20 years)
        pub_year = candidate.get("year")
        if pub_year:
            years_old = max(0, current_year - pub_year)
            s_recency = max(0.0, 1.0 - (years_old / 20.0))
        else:
            s_recency = 0.5

        # Final Hybrid Score
        s_final = round((0.6 * s_semantic) + (0.2 * s_citation) + (0.2 * s_recency), 4)

        paper = Paper(
            id=str(candidate.get("id")),
            doi=candidate["doi"],
            title=candidate.get("title", "Untitled"),
            abstract=candidate.get("abstract") or "",
            source=candidate.get("source", "semantic_scholar"),
            url=candidate.get("url"),
            year=candidate.get("year"),
            published_date=candidate.get("published_date"),
            authors=candidate.get("authors") or [],
            citation_count=citations,
            relevance_score=s_final,
            score_input_basis={
                "semantic_score": round(s_semantic, 4),
                "citation_score": round(s_citation, 4),
                "recency_score": round(s_recency, 4),
            },
            matched_query_ids=candidate.get("matched_query_ids", []),
        )
        ranked_items.append((s_final, paper))

    ranked_items.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in ranked_items[:max_papers]]


class SearchAgent:
    """
    SearchAgent coordinates academic search APIs (Semantic Scholar, arXiv) in parallel,
    paces requests with rate-limiting queues, filters out papers without abstracts,
    deduplicates candidate papers, normalizes DOIs, and performs hybrid 3-factor ranking.
    """

    def __init__(
        self,
        semantic_scholar_client: Optional[SemanticScholarClient] = None,
        arxiv_client: Optional[ArxivClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.semantic_scholar_client = (
            semantic_scholar_client or SemanticScholarClient()
        )
        self.arxiv_client = arxiv_client or ArxivClient()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.llm_client = llm_client or LLMClient()

    async def run(
        self,
        question: str,
        limit: int = 10,
        status: Optional[StatusCallback] = None,
    ) -> SearchResults:
        """
        Execute full search & ranking workflow.
        """
        normalized_q = " ".join((question or "").split()).strip()
        if not normalized_q:
            return SearchResults(warnings=["Search question is empty."])

        # 1. Query decomposition
        sub_queries = decompose_query(normalized_q, llm_client=self.llm_client)
        warnings: List[str] = []
        raw_candidates: List[Dict[str, Any]] = []

        # 2. Parallel multi-source retrieval with source-specific pacing queues
        async def fetch_all_s2() -> List[Dict[str, Any]]:
            s2_batch: List[Dict[str, Any]] = []
            for idx, sq in enumerate(sub_queries, start=1):
                if idx > 1:
                    await asyncio.sleep(SEMANTIC_SCHOLAR_PACING_DELAY_SECONDS)
                try:
                    resp = await self.semantic_scholar_client.search_papers_async(
                        sq, limit=CANDIDATE_LIMIT_PER_SOURCE
                    )
                    for item in resp:
                        item["matched_query_ids"] = [f"Q{idx}"]
                        s2_batch.append(item)
                except Exception as e:
                    msg = f"Semantic Scholar search failed for query '{sq}': {e}"
                    logger.warning(msg)
                    warnings.append(msg)
            return s2_batch

        async def fetch_all_arxiv() -> List[Dict[str, Any]]:
            arxiv_batch: List[Dict[str, Any]] = []
            for idx, sq in enumerate(sub_queries, start=1):
                if idx > 1:
                    await asyncio.sleep(ARXIV_PACING_DELAY_SECONDS)
                try:
                    resp = await self.arxiv_client.search_papers_async(
                        sq, limit=CANDIDATE_LIMIT_PER_SOURCE
                    )
                    for item in resp:
                        item["matched_query_ids"] = [f"Q{idx}"]
                        arxiv_batch.append(item)
                except Exception as e:
                    msg = f"arXiv search failed for query '{sq}': {e}"
                    logger.warning(msg)
                    warnings.append(msg)
            return arxiv_batch

        # Fetch from both sources concurrently
        s2_task = fetch_all_s2()
        arxiv_task = fetch_all_arxiv()
        source_results = await asyncio.gather(
            s2_task, arxiv_task, return_exceptions=True
        )

        for res in source_results:
            if isinstance(res, list):
                raw_candidates.extend(res)
            elif isinstance(res, Exception):
                logger.error(f"Search source execution failed: {res}")

        # 3. Canonical DOI & Metadata Normalization with Strict Abstract Filter
        normalized_candidates: List[Dict[str, Any]] = []
        for candidate in raw_candidates:
            raw_abstract = candidate.get("abstract")
            # Strict filter: drop if abstract is None or len < MIN_ABSTRACT_LENGTH
            if not raw_abstract or len(str(raw_abstract).strip()) < MIN_ABSTRACT_LENGTH:
                continue

            doi = normalize_doi(
                raw_doi=candidate.get("explicit_doi") or candidate.get("doi"),
                arxiv_id=candidate.get("arxiv_id"),
            )
            if not doi:
                continue
            cleaned = normalize_metadata(candidate, canonical_doi=doi)
            if (
                cleaned.get("abstract")
                and len(cleaned["abstract"].strip()) >= MIN_ABSTRACT_LENGTH
            ):
                normalized_candidates.append(cleaned)

        # 4. In-memory Deduplication & Consolidation
        consolidated = consolidate_candidates(normalized_candidates)

        if not consolidated:
            warning_msg = (
                "; ".join(warnings)
                if warnings
                else "No papers with valid abstracts found."
            )
            logger.warning(f"SearchAgent found 0 papers: {warning_msg}")
            return SearchResults(papers=[], warnings=warnings, queries=sub_queries)

        # 5. Hybrid 3-Factor Relevance Ranking (Top-K according to limit)
        ranked_papers = rank_candidates(
            research_question=normalized_q,
            candidates=consolidated,
            embedding_client=self.embedding_client,
            max_papers=limit,
        )

        return SearchResults(
            papers=ranked_papers,
            warnings=warnings,
            queries=sub_queries,
        )
