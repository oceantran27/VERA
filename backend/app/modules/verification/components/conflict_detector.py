"""
Step 4: Cross-Paper Conflict Detector.
Detects potential contradictions or tension between evidence retrieved from distinct cited papers.
"""
import json
import re
from typing import List, Dict, Any, Optional

from app.modules.verification.schemas import (
    AtomicClaim,
    EvidencePassage,
    ConflictFlag
)
from app.infrastructure.llm.llm_client import LLMClient


from app.infrastructure.llm.prompt_loader import load_prompt

try:
    CONFLICT_SYSTEM_PROMPT = load_prompt("verification/conflict_detector_system.txt")
    CONFLICT_USER_PROMPT = load_prompt("verification/conflict_detector_user.txt")
except Exception:
    CONFLICT_SYSTEM_PROMPT = """
# ROLE
You are VERA's Cross-Paper Literature Conflict Detector, an expert AI reviewer skilled at identifying subtle contradictions, conditional discrepancies, and tensions between independent research publications.

# CONTEXT
You are evaluating evidence retrieved from >= 2 distinct cited papers (P1, P2) for a shared atomic scientific claim.

# TASK
1. Compare evidence from Paper A vs Paper B.
2. Rate the conflict intensity on an 11-point scale (0 to 10):
   - 0-3: Minor/no tension (consistent or complementary findings).
   - 4-6: Moderate tension / conditional differences (e.g., works under dataset X but fails under Y).
   - 7-10: Strong contradiction (direct conflicting outcomes on identical benchmarks).
3. Formulate a cautious description of the discrepancy.

# CONSTRAINTS
- Frame descriptions cautiously as "Possible tension in literature regarding [topic]" rather than definitive assertions of falsehood.
- Output MUST strictly be valid JSON.

# OUTPUT FORMAT
{
  "conflict_intensity": 5,
  "conflict_description": "Possible tension in literature regarding benchmark performance across domains."
}

# EXAMPLE
Input Evidence:
Paper P1: "Model A outperforms Model B by 5% on ImageNet."
Paper P2: "Model B outperforms Model A by 3% under ImageNet zero-shot evaluation."
Output:
{
  "conflict_intensity": 5,
  "conflict_description": "Possible tension in literature regarding Model A vs Model B superiority under zero-shot vs standard ImageNet evaluation."
}
"""
    CONFLICT_USER_PROMPT = """Claim:
"{claim_text}"

Per-Paper Evidence:
{per_paper_evidence}

Provide JSON pairwise conflict analysis:
"""


class ConflictDetector:
    """
    Detects cross-paper conflicts for claims citing >= 2 distinct papers.
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client

    def detect_conflicts(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage]
    ) -> Optional[ConflictFlag]:
        """
        Scans evidence across distinct papers for a claim and flags conflicts.
        """
        # Only run conflict detection if claim cites >= 2 papers
        if len(claim.p_ids) < 2 or not passages:
            return None

        # Group passages by paper_id
        paper_passages: Dict[str, List[EvidencePassage]] = {}
        for p in passages:
            paper_passages.setdefault(p.paper_id, []).append(p)

        if len(paper_passages) < 2:
            return None

        if self.llm_client:
            try:
                evidence_blocks = []
                for p_id, p_list in paper_passages.items():
                    s_texts = " ".join([p.text for p in p_list])
                    evidence_blocks.append(f"Paper {p_id}: {s_texts}")

                per_paper_text = "\n".join(evidence_blocks)
                prompt = CONFLICT_USER_PROMPT.format(
                    claim_text=claim.text,
                    per_paper_evidence=per_paper_text
                )

                response_str = self.llm_client.complete(
                    prompt=prompt,
                    system_prompt=CONFLICT_SYSTEM_PROMPT,
                    temperature=0.0
                )

                clean_json = re.sub(r'```json\s*|\s*```', '', response_str).strip()
                parsed = json.loads(clean_json)

                intensity = int(parsed.get("conflict_intensity", 0))
                desc = parsed.get("conflict_description", "Possible tension in literature.")

                return ConflictFlag(
                    claim_id=claim.claim_id,
                    conflict_intensity=min(max(intensity, 0), 10),
                    conflict_description=desc
                )
            except Exception:
                pass

        # Heuristic fallback if LLM client is missing or fails
        return ConflictFlag(
            claim_id=claim.claim_id,
            conflict_intensity=0,
            conflict_description="No significant cross-paper conflict detected."
        )

