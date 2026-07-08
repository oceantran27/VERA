"""
Step 0: Query Decomposer.
Breaks down complex natural language claims into optimized search queries.
"""
from typing import List


class QueryDecomposer:
    """
    Decomposes query using cheap LLMs.
    """
    def decompose(self, query: str) -> List[str]:
        """
        Takes a claim and returns a list of decomposed scientific search queries.
        """
        return [query]
