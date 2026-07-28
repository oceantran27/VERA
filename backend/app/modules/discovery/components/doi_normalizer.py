import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


class DoiNormalizer:
    """
    Normalizes raw DOI strings into canonical lowercase format.
    Provides fallback canonical DOIs using arXiv IDs for preprints without explicit DOIs.
    """

    # ArXiv official DOI prefix assigned by DataCite
    ARXIV_DOI_PREFIX = "10.48550/arXiv"

    def normalize(self, raw_doi: Optional[str] = None, arxiv_id: Optional[str] = None) -> Optional[str]:
        """
        Normalize an explicit DOI or construct a canonical arXiv DOI fallback.

        :param raw_doi: Raw DOI string (e.g. 'https://doi.org/10.1016/j.artint.2021.103500').
        :param arxiv_id: arXiv identifier string (e.g. '2103.12345' or '2103.12345v1').
        :return: Canonical normalized DOI string, or None if invalid.
        """
        if raw_doi and raw_doi.strip():
            cleaned = raw_doi.strip().lower()
            # Remove protocol prefixes
            cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned)
            cleaned = re.sub(r"^doi:\s*", "", cleaned)
            if cleaned:
                return cleaned

        # Fallback to canonical arXiv DOI if arXiv ID is available
        if arxiv_id and arxiv_id.strip():
            # Strip version suffix (e.g., '2103.12345v1' -> '2103.12345')
            base_arxiv_id = arxiv_id.strip().split("v")[0]
            canonical_doi = f"{self.ARXIV_DOI_PREFIX}.{base_arxiv_id}".lower()
            return canonical_doi

        logger.warning("Neither explicit DOI nor valid arXiv ID provided for DOI normalization.")
        return None

