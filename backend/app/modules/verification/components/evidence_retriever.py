"""
Step 2: Evidence Retriever.
Queries the global Evidence Index vector store for matching passages relative to a claim.
"""
from typing import List
from app.shared.schemas.claim import Claim
from app.shared.schemas.passage import Passage


class EvidenceRetriever:
    """
    Retrieves matching evidence passages for a target claim.
    """
    def retrieve_evidence(self, claim: Claim, limit: int = 5) -> List[Passage]:
        """
        Queries vector index and returns relevant passages.
        """
        return []
