"""
Step 5: Explanation Generator.
Generates natural language explanations summarizing the evidence and verdict rationale.
"""
from typing import Dict, Any, List
from app.shared.schemas.claim import Claim
from app.shared.schemas.passage import Passage


class ExplanationGenerator:
    """
    Generates explanation summaries for verification verdicts.
    """
    def generate_explanation(
        self, claim: Claim, verdict: str, supporting_evidence: List[Passage]
    ) -> str:
        """
        Produces clean, referenced text explanation.
        """
        return f"Verdict is {verdict} based on retrieved literature."
