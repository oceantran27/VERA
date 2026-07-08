"""
Step 1: Claim Segmenter.
Splits paragraph text into list of atomic, self-contained testable claims.
"""
from typing import List
from app.shared.schemas.claim import Claim


class ClaimSegmenter:
    """
    Performs segmentation and decontextualization on a paragraph.
    """
    def segment_text(self, text: str) -> List[Claim]:
        """
        Segments text into a list of atomic Claim instances.
        """
        return []
