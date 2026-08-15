"""
Step 5: Explanation & Exposure Builder.
Produces evidence-constrained natural language explanations and constructs UI-ready payloads.
"""
import json
import re
from typing import List, Dict, Any, Optional

from app.modules.verification.schemas import (
    AtomicClaim,
    EvidencePassage,
    StructuredEvidenceRef,
    EntailmentResult,
    ConflictFlag,
    VerificationClaimView
)
from app.infrastructure.llm.llm_client import LLMClient


from app.infrastructure.llm.prompt_loader import load_prompt

try:
    EXPLANATION_SYSTEM_PROMPT = load_prompt("verification/explanation_builder_system.txt")
    EXPLANATION_USER_PROMPT = load_prompt("verification/explanation_builder_user.txt")
except Exception:
    EXPLANATION_SYSTEM_PROMPT = """
# ROLE
You are VERA's Scientific Communication Specialist, responsible for crafting clear, concise, evidence-constrained summaries explaining verification verdicts to researchers.

# CONTEXT
You receive an atomic claim, its verification verdict label (SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONFLICTING), confidence score, retrieved evidence passages, and optional conflict flags.

# TASK
Generate a concise, objective explanation (2-3 sentences max) summarizing why the claim received its verdict.

# CONSTRAINTS
- Quote or paraphrase ONLY from the provided evidence passages.
- DO NOT introduce ungrounded external facts or hallucinated details.
- Explicitly quote the supporting metric or sentence if verdict is SUPPORTED or PARTIALLY_SUPPORTED.
- If a conflict flag exists, mention the literature tension.
- Output raw explanation text without markdown quotes or JSON wrappers.

# OUTPUT FORMAT
Direct string text (2-3 sentences max).

# EXAMPLE
Input Claim: "ESM-2 predicts protein variant effects."
Verdict: SUPPORTED
Evidence: "ESM-2 language model predicts variant effects across 41 benchmark datasets."
Output:
The claim is supported by Paper P2, which demonstrates that the ESM-2 language model predicts protein variant effects across 41 benchmark datasets.
"""
    EXPLANATION_USER_PROMPT = """Claim:
"{claim_text}"

Verdict Label: {label} (Confidence: {confidence})

Evidence Passages:
{evidence_text}

Structured Table Evidence: {structured_text}

Conflict Context: {conflict_text}

Provide concise explanation:
"""


class ExplanationBuilder:
    """
    Constructs VerificationClaimView models with fast, deterministic rule-based explanations (0 LLM call).
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        pass

    def build_claim_view(
        self,
        claim: AtomicClaim,
        entailment: EntailmentResult,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef] = None,
        conflict_flag: Optional[ConflictFlag] = None
    ) -> VerificationClaimView:
        """
        Constructs UI-ready VerificationClaimView for an atomic claim.
        """
        explanation = self.generate_explanation(
            claim=claim,
            entailment=entailment,
            passages=passages,
            structured_evidence=structured_evidence,
            conflict_flag=conflict_flag
        )

        return VerificationClaimView(
            claim_id=claim.claim_id,
            process_id=claim.process_id,
            claim_text=claim.text,
            label=entailment.label,
            confidence=entailment.confidence,
            evidence_passages=passages,
            structured_evidence=structured_evidence,
            explanation=explanation,
            conflict_flag=conflict_flag
        )

    def generate_explanation(
        self,
        claim: AtomicClaim,
        entailment: EntailmentResult,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef] = None,
        conflict_flag: Optional[ConflictFlag] = None
    ) -> str:
        """
        Generates fast rule-based explanation string summarizing verdict rationale (0 LLM call).
        """
        if entailment.label == "SUPPORTED":
            if passages:
                return f"Claim is supported by Paper {passages[0].paper_id} ('{passages[0].text[:120]}...')."
            elif structured_evidence:
                return f"Claim is supported by extracted metric {structured_evidence.metric_name} = {structured_evidence.value}."
            return "Claim is supported by retrieved paper evidence."
        elif entailment.label == "PARTIALLY_SUPPORTED":
            return f"Claim is partially supported by Paper {passages[0].paper_id} with scope differences." if passages else "Claim is partially supported by retrieved evidence."
        elif entailment.label == "CONFLICTING":
            desc = conflict_flag.conflict_description if conflict_flag else "Contradictory findings between source papers."
            return f"Claim shows conflicting evidence across cited papers: {desc}"
        else:
            return "Retrieved abstract evidence is insufficient to verify this claim."


# Alias for backward compatibility
ExplanationGenerator = ExplanationBuilder

