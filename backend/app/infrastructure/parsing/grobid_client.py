"""
GROBID Client Wrapper.
Responsible for converting PDF files into structured XML (TEI format) containing sections, paragraphs, and references.
"""
from typing import Dict, Any


class GrobidClient:
    """
    Client for interacting with a running GROBID service instance.
    """
    def __init__(self, server_url: str):
        self.server_url = server_url

    def parse_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Send a PDF to GROBID server and parse the TEI XML output.
        """
        # TODO: Implement XML parsing and structured sections mapping
        return {}
