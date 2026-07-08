"""
Step 3: Entailment Judge.
Runs a 2-pass assessment (Relevance screening, then Entailment classification) using LLMs.
"""
from typing import List, Dict, Any
from app.shared.schemas.claim import Claim
from app.shared.schemas.passage import Passage
from app.shared.schemas.enums import VerificationLabel


class EntailmentJudge:
    """
    Evaluates whether evidence supports, refutes, or is neutral towards a claim.
    """
    def judge_entailment(self, claim: Claim, evidence: List[Passage]) -> Dict[str, Any]:
        """
        Runs the 2-pass model assessment on evidence versus claim.
        """
        return {
            "label": VerificationLabel.NOT_ENOUGH_INFO,
            "confidence_score": 0.0,
            "relevant_passages": []
        }
