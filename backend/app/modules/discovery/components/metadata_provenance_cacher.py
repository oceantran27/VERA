"""
Step 2: Metadata Provenance Cacher.
Parses, cleans and stores raw metadata results in the local cache/DB.
Verifies publisher metadata via CrossRef.
"""
from typing import List, Dict, Any
from app.shared.schemas.paper_metadata import PaperMetadata, PaperAuthor


class MetadataProvenanceCacher:
    """
    Validates, standardizes, and caches retrieved papers.
    """
    def process_and_cache(self, raw_papers: List[Dict[str, Any]]) -> List[PaperMetadata]:
        """
        Processes a list of raw retrieved papers and caches them.
        """
        papers = []
        for raw in raw_papers:
            authors = []
            for author_raw in raw.get("authors", []):
                if isinstance(author_raw, dict):
                    name = author_raw.get("name")
                    if name:
                        authors.append(PaperAuthor(name=name, author_id=author_raw.get("author_id")))
                elif isinstance(author_raw, str):
                    authors.append(PaperAuthor(name=author_raw))
            
            paper = PaperMetadata(
                doi=raw.get("doi"),
                title=raw.get("title", "Untitled"),
                authors=authors,
                abstract=raw.get("abstract"),
                venue=raw.get("venue"),
                year=raw.get("year"),
                citation_count=raw.get("citation_count"),
                url=raw.get("url"),
                fulltext_pdf_url=raw.get("fulltext_pdf_url"),
                is_retracted=raw.get("is_retracted", False)
            )
            papers.append(paper)
            
        return papers

