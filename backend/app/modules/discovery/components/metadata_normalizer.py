import logging
from typing import Any, Dict, List
from app.modules.discovery.schemas import FullTextStatus

logger = logging.getLogger(__name__)


class MetadataNormalizer:
    """
    Normalizes raw candidate dictionaries into standardized metadata records
    conforming to Layer 1 paper contract definitions.
    """

    def normalize(self, raw_candidate: Dict[str, Any], canonical_doi: str) -> Dict[str, Any]:
        """
        Clean and map raw candidate fields to standardized dictionary structure.

        :param raw_candidate: Dict output from ArxivRetriever.
        :param canonical_doi: Canonical DOI computed by DoiNormalizer.
        :return: Cleaned metadata dictionary.
        """
        title = " ".join((raw_candidate.get("title") or "Untitled").split()).strip()
        abstract = " ".join((raw_candidate.get("abstract") or "").split()).strip() or None

        authors: List[str] = [
            " ".join(author.split()).strip()
            for author in raw_candidate.get("authors", [])
            if author and author.strip()
        ]

        pdf_url = raw_candidate.get("pdf_url")
        full_text_status = (
            FullTextStatus.ARXIV_PDF_AVAILABLE
            if pdf_url
            else FullTextStatus.PDF_URL_MISSING
        )

        return {
            "doi": canonical_doi,
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "published_date": raw_candidate.get("published_date"),
            "updated_date": raw_candidate.get("updated_date"),
            "primary_category": raw_candidate.get("primary_category"),
            "categories": raw_candidate.get("categories", []),
            "pdf_url": pdf_url,
            "entry_url": raw_candidate.get("entry_url"),
            "full_text_status": full_text_status,
            "source_rank": raw_candidate.get("source_rank", 1),
            "source_record_reference": raw_candidate.get(
                "source_record_reference", f"arxiv:{canonical_doi}"
            ),
            "matched_query_ids": raw_candidate.get("matched_query_ids", []),
        }

