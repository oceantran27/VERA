"""
Client wrapper for OpenAlex API.
Used as a primary fallback when other databases yield insufficient results.
"""
import logging
from typing import Dict, Any, List
import httpx

logger = logging.getLogger(__name__)


class OpenAlexClient:
    """
    Handles API communication with OpenAlex registry.
    """
    def __init__(self, api_key: str = ""):
        # Ignore placeholder values from .env
        if api_key and (api_key.startswith("your_") or "placeholder" in api_key.lower() or api_key.endswith("_here")):
            self.api_key = ""
        else:
            self.api_key = api_key


    def search_papers(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search for scientific works and filter based on citations and relevance.
        """
        if not query.strip():
            return []

        url = "https://api.openalex.org/works"
        params = {
            "search": query.strip(),
            "per_page": limit
        }
        
        # OpenAlex requests a polite pool email in headers/user-agent
        headers = {
            "User-Agent": "VERA-Agent/1.0 (mailto:vera-team@example.com)"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = httpx.get(url, params=params, headers=headers, timeout=15.0)
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for work in data.get("results", []):
                # Clean DOI (OpenAlex returns full URL like "https://doi.org/10.1016/j.cell.2017.08.015")
                doi_url = work.get("doi") or ""
                doi = doi_url.replace("https://doi.org/", "").strip() if doi_url else None
                
                # Extract Title
                title = work.get("title") or work.get("display_name") or "Untitled"
                
                # Reconstruct abstract from inverted index
                abstract = ""
                inverted_index = work.get("abstract_inverted_index")
                if inverted_index and isinstance(inverted_index, dict):
                    try:
                        word_positions = []
                        for word, positions in inverted_index.items():
                            if positions:
                                for pos in positions:
                                    word_positions.append((pos, word))
                        word_positions.sort()
                        abstract = " ".join([word for _, word in word_positions])
                    except Exception as e:
                        logger.warning(f"Error reconstructing abstract for OpenAlex work {work.get('id')}: {e}")
                
                # Extract Authors
                authors = []
                for auth in work.get("authorships", []):
                    author_meta = auth.get("author") or {}
                    name = author_meta.get("display_name")
                    if name:
                        authors.append({"name": name.strip()})
                
                # Extract publication year
                year = work.get("publication_year")
                
                # Extract landing page and PDF url
                best_oa = work.get("best_oa_location") or {}
                primary_loc = work.get("primary_location") or {}
                
                fulltext_pdf_url = best_oa.get("pdf_url") or primary_loc.get("pdf_url")
                landing_url = best_oa.get("landing_page_url") or primary_loc.get("landing_page_url") or work.get("id")
                
                papers.append({
                    "id": work.get("id"),
                    "doi": doi,
                    "title": title,
                    "authors": authors,
                    "abstract": abstract,
                    "venue": work.get("primary_location", {}).get("source", {}).get("display_name", "OpenAlex"),
                    "year": year,
                    "url": landing_url,
                    "fulltext_pdf_url": fulltext_pdf_url,
                    "source": "OPENALEX"
                })
                
            return papers
            
        except Exception as e:
            logger.error(f"Error fetching papers from OpenAlex: {e}")
            return []

