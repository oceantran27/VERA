"""
Step 3: Fulltext Availability Checker.
Identifies open access status and fetches direct PDF URLs for caching.
"""
from typing import List
from app.shared.schemas.paper_metadata import PaperMetadata


class FulltextAvailabilityChecker:
    """
    Checks paper URLs for direct PDF access.
    """
    def check_availability(self, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """
        Updates metadata with direct fulltext links if available.
        """
        return papers
