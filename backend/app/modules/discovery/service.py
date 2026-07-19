"""
Layer 1 discovery service implementation.

This service orchestrates the real Layer 1 discovery workflow in-memory:
- Validates input research question
- Direct query assignment (Query Decomposition bypassed per instructions)
- Asynchronous paper retrieval from arXiv API
- Metadata cleaning & DOI normalization
- Paper candidate deduplication & provenance preservation
- Top N ranking (default max_papers = 2)
- Structured console logging of processing steps and final payload

Database persistence is intentionally skipped for this Application Layer implementation.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, List, Optional
from uuid import uuid4

from fastapi import HTTPException, status

from app.modules.discovery.components.arxiv_retriever import ArxivRetriever
from app.modules.discovery.components.candidate_consolidator import CandidateConsolidator
from app.modules.discovery.components.doi_normalizer import DoiNormalizer
from app.modules.discovery.components.metadata_normalizer import MetadataNormalizer
from app.modules.discovery.components.relevance_ranker import RelevanceRanker
from app.modules.discovery.schemas import (
    DiscoveryPaperResponse,
    DiscoveryQueryResponse,
    DiscoveryRunCreateRequest,
    DiscoveryRunResponse,
    DiscoveryRunStatus,
    QueryRetrievalStatus,
    RetrievalMode,
)

logger = logging.getLogger(__name__)


class Layer1DiscoveryService:
    """
    Orchestrates the Layer 1 Discovery workflow using real arXiv API calls and in-memory components.
    """

    def __init__(
        self,
        arxiv_retriever: Optional[ArxivRetriever] = None,
        doi_normalizer: Optional[DoiNormalizer] = None,
        metadata_normalizer: Optional[MetadataNormalizer] = None,
        candidate_consolidator: Optional[CandidateConsolidator] = None,
        relevance_ranker: Optional[RelevanceRanker] = None,
    ) -> None:
        """
        Initialize Layer1DiscoveryService with modular components.
        """
        self.arxiv_retriever = arxiv_retriever or ArxivRetriever()
        self.doi_normalizer = doi_normalizer or DoiNormalizer()
        self.metadata_normalizer = metadata_normalizer or MetadataNormalizer()
        self.candidate_consolidator = candidate_consolidator or CandidateConsolidator()
        self.relevance_ranker = relevance_ranker or RelevanceRanker()

    async def create_discovery_run(
        self, request: DiscoveryRunCreateRequest
    ) -> DiscoveryRunResponse:
        """
        Execute a complete discovery run against the arXiv API.

        :param request: DiscoveryRunCreateRequest containing research_question and options.
        :return: DiscoveryRunResponse containing retrieved and ranked papers.
        """
        print(f"\n[discovery] === START DISCOVERY RUN ===")
        print(f"[discovery] Input Research Question: '{request.research_question}'")

        # 1. Validation & Question Normalization
        normalized_question = self._normalize_question(request.research_question)
        if not normalized_question:
            print("[discovery] ERROR: Empty or whitespace-only research question.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="research_question must contain at least one non-whitespace character.",
            )

        # 2. Determine max_papers (default = 3 per requirement)
        max_papers = 3
        if request.options and request.options.max_papers and request.options.max_papers > 0:
            max_papers = request.options.max_papers


        print(f"[discovery] Configuration: max_papers = {max_papers}")

        discovery_run_id = f"DR-{uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc)

        # 3. Query Generation (Query Decomposition Ignored)
        # Use raw research question directly as Q1 query
        queries = [normalized_question]
        print(f"[discovery] Stage 1 (Query Decomposition): SKIPPED (using direct query Q1: '{normalized_question}')")

        # 4. Asynchronous arXiv Retrieval
        print("[discovery] Stage 2 (arXiv Retrieval): Fetching preprints...")
        raw_candidates: List[dict[str, Any]] = []
        query_responses: List[DiscoveryQueryResponse] = []

        try:
            for index, query_text in enumerate(queries, start=1):
                query_id = f"Q{index}"
                retrieved_items = await self.arxiv_retriever.retrieve(
                    query_id=query_id,
                    query_text=query_text,
                    limit=max(10, max_papers * 2),
                )
                raw_candidates.extend(retrieved_items)
                query_responses.append(
                    DiscoveryQueryResponse(
                        query_id=query_id,
                        query_text=query_text,
                        retrieval_status=(
                            QueryRetrievalStatus.COMPLETED
                            if retrieved_items
                            else QueryRetrievalStatus.COMPLETED_EMPTY
                        ),
                        retrieved_count=len(retrieved_items),
                    )
                )
                print(f"[discovery]   -> Query {query_id} retrieved {len(retrieved_items)} raw candidate(s).")
        except Exception as exc:
            RED_BOLD = "\033[91m\033[1m"
            RESET = "\033[0m"
            print(f"\n{RED_BOLD}[discovery][FAILED] Discovery run halted due to arXiv retrieval failure: {exc}{RESET}\n")

            completed_at = datetime.now(timezone.utc)
            return DiscoveryRunResponse(
                discovery_run_id=discovery_run_id,
                status=DiscoveryRunStatus.FAILED,
                research_question=normalized_question,
                queries=query_responses,
                papers=[],
                total_papers=0,
                warnings=[],
                error={
                    "code": "ARXIV_RETRIEVAL_FAILED",
                    "message": f"arXiv API request failed during discovery run: {exc}",
                },
                created_at=created_at,
                completed_at=completed_at,
            )


        # 5. Metadata Cleaning & DOI Normalization
        print("[discovery] Stage 3 (Normalization): Normalizing metadata and canonical DOIs...")
        normalized_candidates: List[dict[str, Any]] = []
        for candidate in raw_candidates:
            canonical_doi = self.doi_normalizer.normalize(
                raw_doi=candidate.get("explicit_doi"),
                arxiv_id=candidate.get("arxiv_id"),
            )
            if not canonical_doi:
                continue

            cleaned_item = self.metadata_normalizer.normalize(candidate, canonical_doi)
            normalized_candidates.append(cleaned_item)

        # 6. Candidate Consolidation & Deduplication
        print("[discovery] Stage 4 (Consolidation): Deduplicating candidates by canonical DOI...")
        consolidated_candidates = self.candidate_consolidator.consolidate(normalized_candidates)
        print(f"[discovery]   -> {len(consolidated_candidates)} unique paper(s) after deduplication.")

        # 7. Relevance Ranking (Top N Selection, default max_papers = 2)
        print(f"[discovery] Stage 5 (Ranking): Selecting top {max_papers} paper(s)...")
        ranked_candidates = self.relevance_ranker.rank(
            research_question=normalized_question,
            candidates=consolidated_candidates,
            max_papers=max_papers,
        )

        # 8. Construct Response Models
        paper_responses: List[DiscoveryPaperResponse] = [
            DiscoveryPaperResponse(
                doi=item["doi"],
                title=item["title"],
                authors=item["authors"],
                abstract=item["abstract"],
                published_date=item["published_date"],
                updated_date=item["updated_date"],
                primary_category=item["primary_category"],
                categories=item["categories"],
                pdf_url=item["pdf_url"],
                entry_url=item["entry_url"],
                full_text_status=item["full_text_status"],
                relevance_score=item["relevance_score"],
                score_input_basis=item["score_input_basis"],
                matched_query_ids=item["matched_query_ids"],
                retrieval_modes=[RetrievalMode.ARXIV_API],
            )
            for item in ranked_candidates
        ]

        completed_at = datetime.now(timezone.utc)
        run_status = (
            DiscoveryRunStatus.COMPLETED
            if paper_responses
            else DiscoveryRunStatus.COMPLETED_WITH_WARNINGS
        )

        response = DiscoveryRunResponse(
            discovery_run_id=discovery_run_id,
            status=run_status,
            research_question=normalized_question,
            queries=query_responses,
            papers=paper_responses,
            total_papers=len(paper_responses),
            warnings=[],
            error=None,
            created_at=created_at,
            completed_at=completed_at,
        )

        # 9. Console Logging of Final Response
        print("[discovery] === DISCOVERY RUN COMPLETED SUCCESSFULLY ===")
        print("[discovery] Final Output Response Payload:")
        print(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False))
        print(f"[discovery] === END DISCOVERY RUN ===\n")

        return response

    async def get_discovery_run(self, discovery_run_id: str):
        """Placeholder for stored discovery run retrieval."""
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Discovery run lookup is not implemented yet for {discovery_run_id}.",
        )

    async def get_paper_by_doi(self, doi: str):
        """Placeholder for stored paper lookup by DOI."""
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Paper lookup is not implemented yet for DOI {doi}.",
        )

    def _normalize_question(self, research_question: str) -> str:
        """Strip leading/trailing whitespace and collapse internal consecutive spaces."""
        return " ".join((research_question or "").split()).strip()


# Legacy-compatible alias for older imports.
DiscoveryOrchestrator = Layer1DiscoveryService
