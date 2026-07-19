import asyncio
import logging
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
import httpx


logger = logging.getLogger(__name__)

# XML namespaces utilized by the arXiv Atom feed
ARXIV_NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


# ANSI Color escape sequences for RED error logging in development mode
RED_BOLD = "\033[91m\033[1m"
RED = "\033[91m"
RESET = "\033[0m"


class ArxivRetriever:
    """
    Asynchronous retriever adapter for fetching preprints directly from the arXiv API.

    This component queries the arXiv Atom XML feed, parses entry metadata,
    and returns raw paper records with rank order for Layer 1 discovery processing.
    """

    def __init__(
        self,
        base_url: str = "https://export.arxiv.org/api/query",
        timeout_seconds: float = 12.0,
    ) -> None:
        """
        Initialize the ArxivRetriever with configurable endpoint settings.

        :param base_url: The arXiv API base URL.
        :param timeout_seconds: Timeout for external API requests in seconds.
        """
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    async def retrieve(
        self,
        query_id: str,
        query_text: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Execute an async query to the arXiv API and return parsed paper candidates.

        :param query_id: Logical identifier for the query (e.g., 'Q1').
        :param query_text: Cleaned search query string.
        :param limit: Maximum number of candidate papers to request from arXiv.
        :return: List of raw candidate dicts with source rank and metadata.
        """
        cleaned_query = query_text.replace('"', "").strip()
        if not cleaned_query:
            logger.warning(f"[{query_id}] Empty query provided to ArxivRetriever.")
            return []

        # Filter out common stop words to prevent arXiv Lucene syntax errors
        stop_words = {
            "for", "and", "or", "the", "in", "on", "of", "to", "a", "an",
            "is", "with", "by", "as", "at", "from", "that", "this", "it",
        }
        words = [w for w in cleaned_query.split() if w.lower() not in stop_words and len(w) > 2]
        if words:
            formatted_query = " AND ".join(f"all:{w}" for w in words[:3])
        else:
            formatted_query = f"all:{cleaned_query}"

        params = {
            "search_query": formatted_query,
            "start": 0,
            "max_results": max(1, limit),
        }

        logger.info(f"[{query_id}] Sending search request to arXiv: {params}")

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/atom+xml,application/xml",
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                headers=headers,
            ) as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()

            # Parse Atom XML feed
            candidates = self._parse_xml_feed(response.content, query_id)
            logger.info(f"[{query_id}] Successfully retrieved {len(candidates)} candidates from arXiv.")
            return candidates

        except Exception as exc:
            # Print prominent error in RED text for development mode debugging
            print(f"\n{RED_BOLD}[discovery][ERROR] arXiv API Retrieval Failed!{RESET}")
            print(f"{RED}Query ID       : {query_id}{RESET}")
            print(f"{RED}Target Endpoint: {self.base_url}{RESET}")
            print(f"{RED}Search Params  : {params}{RESET}")
            print(f"{RED}Error Type     : {type(exc).__name__}{RESET}")
            print(f"{RED}Error Details  : {exc}{RESET}\n")

            logger.error(f"[{query_id}] arXiv API error: {exc}")
            raise Exception(f"arXiv API request failed for query '{query_id}': {exc}") from exc





    def _parse_xml_feed(self, xml_content: bytes, query_id: str) -> List[Dict[str, Any]]:
        """
        Parse XML bytes from the arXiv Atom feed into standardized raw candidate dictionaries.

        :param xml_content: Raw XML bytes from arXiv HTTP response.
        :param query_id: Logical query identifier for provenance tracking.
        :return: List of structured paper metadata dictionaries.
        """
        root = ET.fromstring(xml_content)
        candidates: List[Dict[str, Any]] = []

        entries = root.findall("atom:entry", ARXIV_NAMESPACES)
        for rank, entry in enumerate(entries, start=1):
            # Extract canonical Atom entry ID
            id_elem = entry.find("atom:id", ARXIV_NAMESPACES)
            raw_id_url = id_elem.text.strip() if id_elem is not None and id_elem.text else ""
            arxiv_id = (
                raw_id_url.split("/abs/")[-1]
                if "/abs/" in raw_id_url
                else raw_id_url.split("/")[-1]
            )

            # Extract Title (normalize internal line breaks and multiple spaces)
            title_elem = entry.find("atom:title", ARXIV_NAMESPACES)
            raw_title = title_elem.text if title_elem is not None and title_elem.text else "Untitled"
            title = " ".join(raw_title.split()).strip()

            # Extract Abstract / Summary
            summary_elem = entry.find("atom:summary", ARXIV_NAMESPACES)
            raw_summary = summary_elem.text if summary_elem is not None and summary_elem.text else ""
            abstract = " ".join(raw_summary.split()).strip()

            # Extract Publication & Update Dates
            published_elem = entry.find("atom:published", ARXIV_NAMESPACES)
            published_date = (
                published_elem.text[:10]
                if published_elem is not None and published_elem.text
                else None
            )

            updated_elem = entry.find("atom:updated", ARXIV_NAMESPACES)
            updated_date = (
                updated_elem.text[:10]
                if updated_elem is not None and updated_elem.text
                else published_date
            )

            # Extract Authors
            authors: List[str] = []
            for author_node in entry.findall("atom:author", ARXIV_NAMESPACES):
                name_elem = author_node.find("atom:name", ARXIV_NAMESPACES)
                if name_elem is not None and name_elem.text:
                    authors.append(name_elem.text.strip())

            # Extract Categories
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

            # Extract Links (Entry URL & PDF URL)
            entry_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id_url
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None

            for link_node in entry.findall("atom:link", ARXIV_NAMESPACES):
                rel = link_node.attrib.get("rel")
                link_type = link_node.attrib.get("type")
                href = link_node.attrib.get("href")

                if (link_type == "application/pdf" or link_node.attrib.get("title") == "pdf") and href:
                    pdf_url = href
                elif (rel == "alternate" or link_type == "text/html") and href:
                    entry_url = href

            # Extract explicit DOI if provided by arXiv
            doi_elem = entry.find("arxiv:doi", ARXIV_NAMESPACES)
            explicit_doi = (
                doi_elem.text.strip()
                if doi_elem is not None and doi_elem.text
                else None
            )

            candidates.append({
                "arxiv_id": arxiv_id,
                "explicit_doi": explicit_doi,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "published_date": published_date,
                "updated_date": updated_date,
                "primary_category": primary_category,
                "categories": categories,
                "pdf_url": pdf_url,
                "entry_url": entry_url,
                "source_rank": rank,
                "source_record_reference": f"arxiv:{arxiv_id}",
                "matched_query_ids": [query_id],
            })

        return candidates

