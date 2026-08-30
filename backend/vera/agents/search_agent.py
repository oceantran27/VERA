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
from vera.schemas import Paper, SearchResults, StatusEvent, SubQueryItem
from vera.search import ArxivClient, SemanticScholarClient

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]

DOI_PREFIX = "10."
ARXIV_DOI_PREFIX = "10.48550/arxiv."
CANDIDATE_LIMIT_PER_SOURCE = 5
MIN_ABSTRACT_LENGTH = 30
PAPERS_PER_SUBQUERY = 3
ARXIV_PACING_DELAY_SECONDS = 3
SEMANTIC_SCHOLAR_PACING_DELAY_SECONDS = 1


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
) -> Tuple[List[SubQueryItem], List[str], List[str]]:
    """
    Decompose a research question into exactly 3 orthogonal academic sub-dimensions
    using an expert academic Chain-of-Thought (CoT) system prompt.
    Returns (sub_queries, assumptions, ambiguities).
    """
    normalized_q = research_question.strip()
    if not normalized_q:
        return [], [], []

    client = llm_client or LLMClient()
    try:
        result = client.generate_json(
            prompt=f'Research Question: "{normalized_q}"',
            system_prompt=QUERY_DECOMPOSITION_SYSTEM,
            temperature=0.0,
        )
        raw_subqueries = result.get("subqueries") or result.get("sub_queries") or []
        assumptions = result.get("assumptions") or []
        ambiguities = result.get("ambiguities") or []

        parsed_items: List[SubQueryItem] = []
        if isinstance(raw_subqueries, list):
            for idx, item in enumerate(raw_subqueries, start=1):
                if isinstance(item, dict):
                    q_id = item.get("id") or f"Q{idx}"
                    intent = item.get("intent") or item.get("query") or normalized_q
                    search_query = (
                        item.get("search_query") or item.get("query") or intent
                    )
                    covers = item.get("covers") or []
                    parsed_items.append(
                        SubQueryItem(
                            id=q_id,
                            intent=intent.strip(),
                            search_query=search_query.strip(),
                            covers=(
                                covers if isinstance(covers, list) else [str(covers)]
                            ),
                        )
                    )
                elif isinstance(item, str) and item.strip():
                    parsed_items.append(
                        SubQueryItem(
                            id=f"Q{idx}",
                            intent=item.strip(),
                            search_query=item.strip(),
                            covers=[],
                        )
                    )

        if parsed_items:
            return parsed_items[:3], assumptions, ambiguities

    except Exception as e:
        logger.warning(
            f"Query decomposition failed, falling back to default 3 orthogonal facets: {e}"
        )

    # Fallback to 3 structured orthogonal facets
    fallback_items = [
        SubQueryItem(
            id="Q1",
            intent=f"System architecture and frameworks for {normalized_q}",
            search_query=normalized_q,
            covers=["Core Architecture"],
        ),
        SubQueryItem(
            id="Q2",
            intent=f"Verification, fact-checking, and evaluation methods for {normalized_q}",
            search_query=f"{normalized_q} verification methodology",
            covers=["Verification Methods"],
        ),
        SubQueryItem(
            id="Q3",
            intent=f"Comparative benchmarks, datasets, and limitations for {normalized_q}",
            search_query=f"{normalized_q} benchmark evaluation datasets",
            covers=["Benchmarks"],
        ),
    ]
    return fallback_items, [], []


def rank_candidates(
    query_text: str = "",
    candidates: Optional[List[Dict[str, Any]]] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    max_papers: int = PAPERS_PER_SUBQUERY,
    research_question: Optional[str] = None,
) -> List[Paper]:
    """
    Rank candidate papers for a specific sub-query via a hybrid 3-factor score:
    Score = 0.6 * SemanticSimilarity(query_text, doc) + 0.2 * CitationScore + 0.2 * RecencyScore.
    """
    candidates_list = candidates or []
    if not candidates_list:
        return []

    effective_query = query_text or research_question or ""
    client = embedding_client or EmbeddingClient()
    current_year = datetime.now(timezone.utc).year

    # 1. Semantic embeddings for this specific sub-query
    query_vec = client.get_embedding(effective_query, is_query=True)
    doc_texts = [
        f"{c.get('title', '')}. {c.get('abstract', '')}" for c in candidates_list
    ]
    doc_vecs = client.get_embeddings(doc_texts)

    # 2. Maximum citations for log-normalization
    max_citations = max(
        [int(c.get("citation_count") or 0) for c in candidates_list] or [1]
    )
    max_citations = max(max_citations, 1)

    ranked_items: List[Tuple[float, Paper]] = []

    for idx, candidate in enumerate(candidates_list):
        # Semantic Score (Cosine similarity with this sub-query)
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


def union_per_query_papers(papers_by_query: List[List[Paper]]) -> List[Paper]:
    """
    Consolidate per-subquery Top-K papers into a single unique union list.
    Preserves highest relevance score and unifies matched query IDs.
    """
    by_doi: Dict[str, Paper] = {}

    for paper_list in papers_by_query:
        for paper in paper_list:
            doi = paper.doi
            if doi not in by_doi:
                by_doi[doi] = paper.model_copy(deep=True)
            else:
                existing = by_doi[doi]
                # Merge matched queries
                combined_queries = sorted(
                    list(
                        set(existing.matched_query_ids).union(
                            set(paper.matched_query_ids)
                        )
                    )
                )
                existing.matched_query_ids = combined_queries

                # Keep higher relevance score
                if paper.relevance_score > existing.relevance_score:
                    existing.relevance_score = paper.relevance_score
                    existing.score_input_basis = paper.score_input_basis

                # Keep longer abstract
                if len(paper.abstract) > len(existing.abstract):
                    existing.abstract = paper.abstract

                # Keep higher citation count
                if paper.citation_count > existing.citation_count:
                    existing.citation_count = paper.citation_count

    # Sort final unique list descending by relevance_score
    unique_papers = list(by_doi.values())
    unique_papers.sort(key=lambda p: p.relevance_score, reverse=True)
    return unique_papers


class SearchAgent:
    """
    SearchAgent coordinates academic search APIs (Semantic Scholar, arXiv) in parallel,
    paces requests with rate-limiting queues, filters out papers without abstracts,
    ranks candidates per sub-query (Top-3 each), and returns the Unique Union of papers.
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
        papers_per_subquery: int = PAPERS_PER_SUBQUERY,
        status: Optional[StatusCallback] = None,
    ) -> SearchResults:
        """
        Execute full search & per-subquery ranking workflow with unique union consolidation.
        """
        normalized_q = " ".join((question or "").split()).strip()
        if not normalized_q:
            return SearchResults(warnings=["Search question is empty."])

        # 1. Query decomposition
        sub_queries, assumptions, ambiguities = decompose_query(
            normalized_q, llm_client=self.llm_client
        )
        print(
            f"\n[VERA SearchAgent] Decomposed into {len(sub_queries)} orthogonal sub-queries:"
        )
        for sq in sub_queries:
            print(f"  [{sq.id}] Intent: {sq.intent}")
            print(f"       Search Query: '{sq.search_query}'")

        if status:
            await status(
                StatusEvent(
                    event="agent_progress",
                    agent="SearchAgent",
                    message=f"Decomposed query into {len(sub_queries)} orthogonal sub-queries.",
                    data={
                        "sub_queries": [
                            sq.model_dump(mode="json") for sq in sub_queries
                        ],
                        "assumptions": assumptions,
                        "ambiguities": ambiguities,
                    },
                )
            )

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
                        sq.search_query, limit=CANDIDATE_LIMIT_PER_SOURCE
                    )
                    for item in resp:
                        item["matched_query_ids"] = [sq.id]
                        s2_batch.append(item)
                except Exception as e:
                    msg = f"Semantic Scholar search failed for query '{sq.search_query}': {e}"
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
                        sq.search_query, limit=CANDIDATE_LIMIT_PER_SOURCE
                    )
                    for item in resp:
                        item["matched_query_ids"] = [sq.id]
                        arxiv_batch.append(item)
                except Exception as e:
                    msg = f"arXiv search failed for query '{sq.search_query}': {e}"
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

        if not normalized_candidates:
            warning_msg = (
                "; ".join(warnings)
                if warnings
                else "No papers with valid abstracts found."
            )
            logger.warning(f"SearchAgent found 0 papers: {warning_msg}")
            return SearchResults(
                papers=[],
                warnings=warnings,
                queries=[sq.search_query for sq in sub_queries],
                sub_queries=sub_queries,
                assumptions=assumptions,
                ambiguities=ambiguities,
            )

        # 4. Per-Subquery Ranking & Top-3 Selection
        top_papers_by_query: List[List[Paper]] = []
        for sq in sub_queries:
            q_id = sq.id
            # Extract candidates retrieved for this specific sub-query
            candidates_for_q = [
                c
                for c in normalized_candidates
                if q_id in c.get("matched_query_ids", [])
            ]
            if not candidates_for_q:
                # If no candidates matched specifically, use all normalized candidates
                candidates_for_q = normalized_candidates

            # Consolidate candidates within this subquery pool
            consolidated_q = consolidate_candidates(candidates_for_q)

            # Rank candidates against the sub-query's rich intent
            ranked_q = rank_candidates(
                query_text=sq.intent,
                candidates=consolidated_q,
                embedding_client=self.embedding_client,
                max_papers=papers_per_subquery,
            )
            top_papers_by_query.append(ranked_q)

        # 5. Unique Union Consolidation across all Sub-queries (N <= 3 * 3)
        final_papers = union_per_query_papers(top_papers_by_query)

        return SearchResults(
            papers=final_papers,
            warnings=warnings,
            queries=[sq.search_query for sq in sub_queries],
            sub_queries=sub_queries,
            assumptions=assumptions,
            ambiguities=ambiguities,
        )
