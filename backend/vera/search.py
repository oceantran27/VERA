"""
External academic search clients for Semantic Scholar and arXiv.
"""

from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import httpx

from vera.config import settings

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "VERA/0.2.0 (Scientific Literature Synthesis Assistant; mailto:contact@vera-research.org)",
    "Accept": "application/json",
}

ARXIV_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class SemanticScholarClient:
    """
    Search and retrieve scientific papers via the Semantic Scholar Graph API.
    """

    def __init__(self, api_key: Optional[str] = None, timeout: float = 15.0) -> None:
        raw_key = api_key if api_key is not None else settings.SEMANTIC_SCHOLAR_API_KEY
        if raw_key and (
            raw_key.startswith("your_")
            or "placeholder" in raw_key.lower()
            or raw_key.endswith("_here")
        ):
            self.api_key = ""
        else:
            self.api_key = raw_key.strip() if raw_key else ""
        self.timeout = timeout

    async def search_papers_async(
        self, query: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Asynchronously search for papers matching a query with 429 retry support.
        """
        cleaned = query.strip()
        if not cleaned:
            return []

        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params: Dict[str, Any] = {
            "query": cleaned,
            "limit": limit,
            "fields": "title,authors,abstract,year,externalIds,url,citationCount,publicationDate",
        }
        headers = dict(DEFAULT_HEADERS)
        if self.api_key:
            headers["x-api-key"] = self.api_key

        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, follow_redirects=True, headers=headers
                ) as client:
                    response = await client.get(url, params=params)
                    if response.status_code == 429:
                        if attempt < max_attempts:
                            await asyncio.sleep(1.5)
                            continue
                        logger.warning(
                            "Semantic Scholar HTTP 429 (Rate limit exceeded). "
                            "Consider setting SEMANTIC_SCHOLAR_API_KEY in .env for higher rate limits."
                        )
                        return []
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

                    papers.append(
                        {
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
                        }
                    )

                return papers
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    logger.warning(
                        "Semantic Scholar HTTP 429 Rate Limit. "
                        "Add SEMANTIC_SCHOLAR_API_KEY in .env to increase quota."
                    )
                else:
                    logger.warning(f"Semantic Scholar HTTP error: {e}")
                return []
            except Exception as e:
                if attempt < max_attempts:
                    await asyncio.sleep(1.0)
                    continue
                logger.warning(f"Error fetching papers from Semantic Scholar: {e}")
                return []

        return []


class ArxivClient:
    """
    Search and retrieve preprint papers directly from the arXiv API.
    """

    def __init__(
        self,
        base_url: str = "https://export.arxiv.org/api/query",
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout

    async def search_papers_async(
        self, query: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Asynchronously search for preprint papers on arXiv with query sanitization.
        """
        # Clean punctuation and extra symbols
        cleaned_query = re.sub(r"[^\w\s-]", " ", query).strip()
        if not cleaned_query:
            return []

        stop_words = {
            "for",
            "and",
            "or",
            "the",
            "in",
            "on",
            "of",
            "to",
            "a",
            "an",
            "is",
            "with",
            "by",
            "as",
            "at",
            "from",
            "that",
            "this",
            "it",
            "than",
            "better",
            "versus",
            "vs",
        }
        words = [
            w
            for w in cleaned_query.split()
            if w.lower() not in stop_words and len(w) > 2
        ]
        formatted_query = (
            " AND ".join(f"all:{w}" for w in words[:4])
            if words
            else f"all:{cleaned_query}"
        )

        params: Dict[str, Any] = {
            "search_query": formatted_query,
            "start": 0,
            "max_results": max(1, limit),
        }
        headers = {
            **DEFAULT_HEADERS,
            "Accept": "application/atom+xml,application/xml",
        }

        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, follow_redirects=True, headers=headers
                ) as client:
                    response = await client.get(self.base_url, params=params)
                    if response.status_code == 429:
                        if attempt < max_attempts:
                            await asyncio.sleep(5.0)
                            continue
                        logger.warning("arXiv HTTP 429 (Rate limit exceeded).")
                        return []
                    response.raise_for_status()

                return self._parse_xml_feed(response.content)
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                if attempt < max_attempts:
                    await asyncio.sleep(2.0)
                    continue
                logger.warning(
                    f"arXiv network/timeout error after {attempt} attempts: {e}"
                )
                return []
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    if attempt < max_attempts:
                        await asyncio.sleep(5.0)
                        continue
                    logger.warning("arXiv HTTP 429 Rate Limit exceeded.")
                else:
                    logger.warning(f"arXiv HTTP error: {e}")
                return []
            except Exception as e:
                if attempt < max_attempts:
                    await asyncio.sleep(1.0)
                    continue
                logger.warning(f"Error fetching papers from arXiv: {e}")
                return []

        return []

    def _parse_xml_feed(self, xml_content: bytes) -> List[Dict[str, Any]]:
        root = ET.fromstring(xml_content)
        candidates: List[Dict[str, Any]] = []

        for rank, entry in enumerate(
            root.findall("atom:entry", ARXIV_NAMESPACES), start=1
        ):
            id_elem = entry.find("atom:id", ARXIV_NAMESPACES)
            raw_id_url = (
                id_elem.text.strip() if id_elem is not None and id_elem.text else ""
            )
            arxiv_id = (
                raw_id_url.split("/abs/")[-1]
                if "/abs/" in raw_id_url
                else raw_id_url.split("/")[-1]
            )

            title_elem = entry.find("atom:title", ARXIV_NAMESPACES)
            title = " ".join(
                (
                    title_elem.text
                    if title_elem is not None and title_elem.text
                    else "Untitled"
                ).split()
            ).strip()

            summary_elem = entry.find("atom:summary", ARXIV_NAMESPACES)
            abstract = " ".join(
                (
                    summary_elem.text
                    if summary_elem is not None and summary_elem.text
                    else ""
                ).split()
            ).strip()

            published_elem = entry.find("atom:published", ARXIV_NAMESPACES)
            published_date = (
                published_elem.text[:10]
                if published_elem is not None and published_elem.text
                else None
            )

            authors = [
                author_node.find("atom:name", ARXIV_NAMESPACES).text.strip()  # type: ignore[union-attr]
                for author_node in entry.findall("atom:author", ARXIV_NAMESPACES)
                if author_node.find("atom:name", ARXIV_NAMESPACES) is not None
                and author_node.find("atom:name", ARXIV_NAMESPACES).text  # type: ignore[union-attr]
            ]

            prim_cat_elem = entry.find("arxiv:primary_category", ARXIV_NAMESPACES)
            primary_category = (
                prim_cat_elem.attrib.get("term") if prim_cat_elem is not None else None
            )

            categories: List[str] = []
            for cat_node in entry.findall("atom:category", ARXIV_NAMESPACES):
                term = cat_node.attrib.get("term")
                if term:
                    categories.append(term)
                    if not primary_category:
                        primary_category = term

            entry_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id_url
            for link_node in entry.findall("atom:link", ARXIV_NAMESPACES):
                href = link_node.attrib.get("href")
                if (
                    link_node.attrib.get("rel") == "alternate"
                    or link_node.attrib.get("type") == "text/html"
                ) and href:
                    entry_url = href

            doi_elem = entry.find("arxiv:doi", ARXIV_NAMESPACES)
            explicit_doi = (
                doi_elem.text.strip()
                if doi_elem is not None and doi_elem.text
                else None
            )

            candidates.append(
                {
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
                }
            )

        return candidates
