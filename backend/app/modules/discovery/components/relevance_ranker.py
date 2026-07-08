"""
Step 4: Relevance Ranker.
Ranks retrieved paper candidates by relevance to the query.
"""
from typing import List
from app.shared.schemas.paper_metadata import PaperMetadata


class RelevanceRanker:
    """
    Ranks papers using lexical, semantic, or LLM-based scoring.
    """
    def rank(self, query: str, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """
        Sorts the papers based on relevance score.
        """
        return papers
