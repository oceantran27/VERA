"""
Fallback PDF Parser using PyMuPDF (fitz).
Provides a lightweight parser when GROBID is unavailable or fails.
"""
from typing import Dict, Any


class PyMuPDFFallbackParser:
    """
    Parses PDF using local PyMuPDF logic.
    """
    def parse_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract basic metadata and raw pages from the PDF.
        """
        # TODO: Implement local text extraction fallback
        return {}
