"""
Step 3: Fulltext Availability Checker.
Identifies open access status and fetches direct PDF URLs for caching.
"""
from typing import List
from app.shared.schemas.paper_metadata import PaperMetadata


class FulltextAvailabilityChecker:
    """
    Checks paper URLs for direct PDF access and classifies availability status.
    """
    def check_availability(self, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """
        Updates metadata with direct fulltext links if available.
        """
        for paper in papers:
            pdf_url = paper.fulltext_pdf_url
            
            if pdf_url and pdf_url.strip():
                # Direct PDF link is available
                pdf_url_lower = pdf_url.lower().strip()
                if "arxiv.org" in pdf_url_lower:
                    paper.pdf_source_type = "arXiv PDF"
                else:
                    paper.pdf_source_type = "open-access publisher"
                paper.full_text_available = True
            elif (paper.url and paper.url.strip()) or (paper.doi and paper.doi.strip()):
                # No direct PDF link but page URL or DOI is available for manual gathering / scraping
                paper.pdf_source_type = "cần thu thập thủ công"
                paper.full_text_available = False
            else:
                # No links or identifiers available
                paper.pdf_source_type = "không khả dụng"
                paper.full_text_available = False
                
        return papers

