"""
Client wrapper for Semantic Scholar API.
Responsible for retrieving metadata, citations, and abstracts.
"""
import logging
from typing import Dict, Any, List
import httpx

logger = logging.getLogger(__name__)


class SemanticScholarClient:
    """
    Handles API communication with Semantic Scholar.
    """
    def __init__(self, api_key: str = ""):
        # Ignore placeholder values from .env
        if api_key and (api_key.startswith("your_") or "placeholder" in api_key.lower() or api_key.endswith("_here")):
            self.api_key = ""
        else:
            self.api_key = api_key


    def search_papers(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search for papers matching a query.
        """
        if not query.strip():
            return []

        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query.strip(),
            "limit": limit,
            "fields": "title,authors,abstract,year,externalIds,url,openAccessPdf,citationCount"
        }
        
        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        try:
            response = httpx.get(url, params=params, headers=headers, timeout=15.0)
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for paper in data.get("data", []):
                external_ids = paper.get("externalIds") or {}
                doi = external_ids.get("DOI")
                arxiv_id = external_ids.get("ArXiv")
                
                # Extract Authors
                authors = []
                for auth in paper.get("authors", []):
                    name = auth.get("name")
                    if name:
                        authors.append({"name": name.strip()})
                
                # Extract PDF URL
                open_access = paper.get("openAccessPdf") or {}
                fulltext_pdf_url = open_access.get("url")
                
                papers.append({
                    "id": paper.get("paperId"),
                    "doi": doi,
                    "arxiv_id": arxiv_id,
                    "title": paper.get("title") or "Untitled",
                    "authors": authors,
                    "abstract": paper.get("abstract") or "",
                    "venue": "Semantic Scholar",
                    "year": paper.get("year"),
                    "url": paper.get("url"),
                    "fulltext_pdf_url": fulltext_pdf_url,
                    "citation_count": paper.get("citationCount"),
                    "source": "SEMANTIC_SCHOLAR"
                })
                
            return papers
            
        except Exception as e:
            logger.error(f"Error fetching papers from Semantic Scholar: {e}")
            return []

    def get_paper_details(self, paper_id: str) -> Dict[str, Any]:
        """
        Get full details for a specific paper.
        """
        if not paper_id:
            return {}
            
        url = f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
        params = {
            "fields": "title,authors,abstract,year,externalIds,url,openAccessPdf,citationCount"
        }
        
        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key
            
        try:
            response = httpx.get(url, params=params, headers=headers, timeout=15.0)
            response.raise_for_status()
            paper = response.json()
            
            external_ids = paper.get("externalIds") or {}
            doi = external_ids.get("DOI")
            arxiv_id = external_ids.get("ArXiv")
            
            authors = []
            for auth in paper.get("authors", []):
                name = auth.get("name")
                if name:
                    authors.append({"name": name.strip()})
                    
            open_access = paper.get("openAccessPdf") or {}
            fulltext_pdf_url = open_access.get("url")
            
            return {
                "id": paper.get("paperId"),
                "doi": doi,
                "arxiv_id": arxiv_id,
                "title": paper.get("title") or "Untitled",
                "authors": authors,
                "abstract": paper.get("abstract") or "",
                "venue": "Semantic Scholar",
                "year": paper.get("year"),
                "url": paper.get("url"),
                "fulltext_pdf_url": fulltext_pdf_url,
                "citation_count": paper.get("citationCount"),
                "source": "SEMANTIC_SCHOLAR"
            }
        except Exception as e:
            logger.error(f"Error fetching paper details from Semantic Scholar for ID {paper_id}: {e}")
            return {}

