"""
External academic search clients for Semantic Scholar and arXiv.
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
import httpx

from vera.config import settings

logger = logging.getLogger(__name__)

ARXIV_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class SemanticScholarClient:
    """
    Search and retrieve scientific papers via the Semantic Scholar Graph API.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        raw_key = api_key if api_key is not None else settings.SEMANTIC_SCHOLAR_API_KEY
        if raw_key and (raw_key.startswith("your_") or "placeholder" in raw_key.lower()):
            self.api_key = ""
        else:
            self.api_key = raw_key

    async def search_papers_async(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Asynchronously search for papers matching a query.
        """
        if not query.strip():
            return []

        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query.strip(),
            "limit": limit,
            "fields": "title,authors,abstract,year,externalIds,url,citationCount,publicationDate",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        try:
            async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers=headers) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()

            papers: List[Dict[str, Any]] = []
            for paper in data.get("data", []):
                external_ids = paper.get("externalIds") or {}
                doi = external_ids.get("DOI")
                arxiv_id = external_ids.get("ArXiv")

                authors = [
                    auth.get("name").strip()
                    for auth in paper.get("authors", [])
                    if auth.get("name") and auth.get("name").strip()
                ]

                pub_date = paper.get("publicationDate")
                if not pub_date and paper.get("year"):
                    pub_date = f"{paper.get('year')}-01-01"

                papers.append({
                    "id": paper.get("paperId"),
                    "doi": doi,
                    "explicit_doi": doi,
                    "arxiv_id": arxiv_id,
                    "title": paper.get("title") or "Untitled",
                    "authors": authors,
                    "abstract": paper.get("abstract") or "",
                    "venue": "Semantic Scholar",
                    "published_date": pub_date,
                    "entry_url": paper.get("url"),
                    "citation_count": paper.get("citationCount") or 0,
                    "source": "semantic_scholar",
                    "retrieval_mode": "SEMANTIC_SCHOLAR",
                    "source_record_reference": f"semantic_scholar:{paper.get('paperId')}",
                })

            return papers
        except Exception as e:
            logger.warning(f"Error fetching papers from Semantic Scholar: {e}")
            return []


class ArxivClient:
    """
    Search and retrieve preprint papers directly from the arXiv API.
    """

    def __init__(self, base_url: str = "https://export.arxiv.org/api/query", timeout: float = 12.0) -> None:
        self.base_url = base_url
        self.timeout = timeout

    async def search_papers_async(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Asynchronously search for preprint papers on arXiv.
        """
        cleaned_query = query.replace('"', "").strip()
        if not cleaned_query:
            return []

        stop_words = {
            "for", "and", "or", "the", "in", "on", "of", "to", "a", "an",
            "is", "with", "by", "as", "at", "from", "that", "this", "it",
        }
        words = [w for w in cleaned_query.split() if w.lower() not in stop_words and len(w) > 2]
        formatted_query = " AND ".join(f"all:{w}" for w in words[:3]) if words else f"all:{cleaned_query}"

        params = {
            "search_query": formatted_query,
            "start": 0,
            "max_results": max(1, limit),
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/atom+xml,application/xml",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True, headers=headers) as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()

            return self._parse_xml_feed(response.content)
        except Exception as e:
            logger.warning(f"Error fetching papers from arXiv: {e}")
            return []

    def _parse_xml_feed(self, xml_content: bytes) -> List[Dict[str, Any]]:
        root = ET.fromstring(xml_content)
        candidates: List[Dict[str, Any]] = []

        for rank, entry in enumerate(root.findall("atom:entry", ARXIV_NAMESPACES), start=1):
            id_elem = entry.find("atom:id", ARXIV_NAMESPACES)
            raw_id_url = id_elem.text.strip() if id_elem is not None and id_elem.text else ""
            arxiv_id = (
                raw_id_url.split("/abs/")[-1]
                if "/abs/" in raw_id_url
                else raw_id_url.split("/")[-1]
            )

            title_elem = entry.find("atom:title", ARXIV_NAMESPACES)
            raw_title = title_elem.text if title_elem is not None and title_elem.text else "Untitled"
            title = " ".join(raw_title.split()).strip()

            summary_elem = entry.find("atom:summary", ARXIV_NAMESPACES)
            raw_summary = summary_elem.text if summary_elem is not None and summary_elem.text else ""
            abstract = " ".join(raw_summary.split()).strip()

            published_elem = entry.find("atom:published", ARXIV_NAMESPACES)
            published_date = published_elem.text[:10] if published_elem is not None and published_elem.text else None

            authors: List[str] = []
            for author_node in entry.findall("atom:author", ARXIV_NAMESPACES):
                name_elem = author_node.find("atom:name", ARXIV_NAMESPACES)
                if name_elem is not None and name_elem.text:
                    authors.append(name_elem.text.strip())

            categories: List[str] = []
            primary_category: Optional[str] = None
            prim_cat_elem = entry.find("arxiv:primary_category", ARXIV_NAMESPACES)
            if prim_cat_elem is not None:
                primary_category = prim_cat_elem.attrib.get("term")

            for cat_node in entry.findall("atom:category", ARXIV_NAMESPACES):
                term = cat_node.attrib.get("term")
                if term:
                    categories.append(term)
                    if not primary_category:
                        primary_category = term

            entry_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id_url
            for link_node in entry.findall("atom:link", ARXIV_NAMESPACES):
                if (link_node.attrib.get("rel") == "alternate" or link_node.attrib.get("type") == "text/html") and link_node.attrib.get("href"):
                    entry_url = link_node.attrib.get("href")

            doi_elem = entry.find("arxiv:doi", ARXIV_NAMESPACES)
            explicit_doi = doi_elem.text.strip() if doi_elem is not None and doi_elem.text else None

            candidates.append({
                "arxiv_id": arxiv_id,
                "explicit_doi": explicit_doi,
                "doi": explicit_doi,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "published_date": published_date,
                "primary_category": primary_category,
                "categories": categories,
                "entry_url": entry_url,
                "citation_count": 0,
                "source": "arxiv",
                "retrieval_mode": "ARXIV_API",
                "source_rank": rank,
                "source_record_reference": f"arxiv:{arxiv_id}",
            })

        return candidates
