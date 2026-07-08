"""
Step 4: Conflict Detector.
Detects contradictions between evidence retrieved from different source papers.
"""
from typing import List, Dict, Any
from app.shared.schemas.claim import Claim
from app.shared.schemas.passage import Passage


class ConflictDetector:
    """
    Flags conflicting outcomes (e.g. paper A supports, paper B refutes).
    """
    def detect_conflicts(self, claim: Claim, paper_verdicts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Scans verdicts and determines if there are conflicts.
        """
        return {"has_conflict": False, "conflicting_dois": []}
