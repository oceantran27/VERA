"""
Step 1: Multi Source Retriever.
Queries multiple APIs parallelly or sequentially with fallbacks.
"""
import logging
import re
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.infrastructure.external_apis.arxiv_client import ArXivClient
from app.infrastructure.external_apis.openalex_client import OpenAlexClient
from app.infrastructure.external_apis.semantic_scholar_client import SemanticScholarClient
from app.config import settings

logger = logging.getLogger(__name__)


class MultiSourceRetriever:
    """
    Coordinates searches across different academic data sources.
    """
    def __init__(self):
        self.arxiv_client = ArXivClient()
        self.openalex_client = OpenAlexClient(api_key=settings.OPENALEX_KEY if hasattr(settings, 'OPENALEX_KEY') else getattr(settings, 'OPENALEX_API_KEY', ""))
        self.semantic_scholar_client = SemanticScholarClient(api_key=settings.SEMANTIC_SCHOLAR_API_KEY)

    def _normalize_title(self, title: str) -> str:
        """
        Normalize a title string for fuzzy matching.
        """
        if not title:
            return ""
        # Lowercase and remove all non-alphanumeric characters
        return re.sub(r'[^a-z0-9]', '', title.lower())

    def retrieve(self, queries: List[str]) -> List[Dict[str, Any]]:
        """
        Executes searches in parallel across arXiv, OpenAlex, and Semantic Scholar,
        merging and deduplicating the results.
        """
        if not queries:
            return []

        raw_results = []
        
        # We query all sources in parallel for each sub-query
        def search_source(source_name: str, query: str) -> List[Dict[str, Any]]:
            try:
                if source_name == "arxiv":
                    return self.arxiv_client.search_papers(query, limit=10)
                elif source_name == "openalex":
                    return self.openalex_client.search_papers(query, limit=10)
                elif source_name == "semantic_scholar":
                    # If Semantic Scholar API key is missing, we still try to call it
                    # but it may fail or rate limit, which is handled gracefully by try-except
                    return self.semantic_scholar_client.search_papers(query, limit=10)
            except Exception as e:
                logger.error(f"Error querying {source_name} for query '{query}': {e}")
            return []

        # Execute searches in parallel
        sources = ["arxiv", "openalex", "semantic_scholar"]
        futures = []
        with ThreadPoolExecutor(max_workers=10) as executor:
            for query in queries:
                for source in sources:
                    futures.append(executor.submit(search_source, source, query))
            
            for future in as_completed(futures):
                res = future.result()
                if res:
                    raw_results.extend(res)

        # Graph-like deduplication
        resolved_papers: Dict[int, Dict[str, Any]] = {}
        key_to_paper_id: Dict[str, int] = {}
        paper_counter = 0

        for paper in raw_results:
            title = paper.get("title") or ""
            year = paper.get("year")
            doi = paper.get("doi")
            
            # Extract arxiv_id
            arxiv_id = paper.get("arxiv_id")
            if not arxiv_id and paper.get("source") == "ARXIV":
                arxiv_id = paper.get("id")

            # Formulate potential keys
            keys = []
            if doi:
                keys.append(f"doi:{doi.lower().strip()}")
            if arxiv_id:
                keys.append(f"arxiv:{arxiv_id.strip()}")
            
            normalized_title = self._normalize_title(title)
            if normalized_title and year:
                keys.append(f"title_year:{normalized_title}_{year}")
            elif normalized_title:
                keys.append(f"title_only:{normalized_title}")

            # Check if this paper matches any existing key
            matching_paper_id = None
            for key in keys:
                if key in key_to_paper_id:
                    matching_paper_id = key_to_paper_id[key]
                    break

            if matching_paper_id is not None:
                # Merge current paper metadata into the existing resolved paper
                existing = resolved_papers[matching_paper_id]
                
                # Update missing fields
                for field in ["doi", "abstract", "url", "fulltext_pdf_url", "year", "citation_count"]:
                    if not existing.get(field) and paper.get(field):
                        existing[field] = paper[field]
                
                # Keep track of the source provenance
                if "sources" not in existing:
                    existing["sources"] = {existing.get("source")}
                existing["sources"].add(paper.get("source"))

                # Keep the best authors list (longest)
                if len(existing.get("authors", [])) < len(paper.get("authors", [])):
                    existing["authors"] = paper["authors"]
                
                # Link all keys of the current paper to the matching paper ID
                for key in keys:
                    key_to_paper_id[key] = matching_paper_id
            else:
                # Create a new resolved paper
                paper_id = paper_counter
                paper_counter += 1
                
                # Initialize sources set
                paper["sources"] = {paper.get("source")}
                resolved_papers[paper_id] = paper
                
                # Map all keys to this new paper ID
                for key in keys:
                    key_to_paper_id[key] = paper_id

        return list(resolved_papers.values())

