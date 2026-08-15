"""
Step 3: Warranted-Entailment Judge.
Evaluates claim entailment against evidence passages and structured comparison refs via cascade gate and LLM escalation.
"""
import json
import re
from typing import List, Dict, Any, Optional, Tuple

from app.modules.verification.schemas import (
    AtomicClaim,
    EvidencePassage,
    StructuredEvidenceRef,
    EntailmentResult
)
from app.infrastructure.llm.llm_client import LLMClient


from app.infrastructure.llm.prompt_loader import load_prompt

try:
    ENSEMBLE_ENTAILMENT_SYSTEM_PROMPT = load_prompt("verification/entailment_judge_system.txt")
    ENSEMBLE_ENTAILMENT_USER_PROMPT = load_prompt("verification/entailment_judge_user.txt")
except Exception:
    ENSEMBLE_ENTAILMENT_SYSTEM_PROMPT = """
# ROLE
You are VERA's Lead Scientific Entailment Judge, a rigorous AI validator specialized in evaluating whether scientific evidence supports, partially supports, refutes, or conflicts with an atomic assertion.

# CONTEXT
You are verifying an atomic scientific claim against retrieved abstract sentence passages and structured comparison table metrics. Claims may cite single or multiple papers ([P1, P2]).

# TASK
Perform a 3-stage sequential evaluation:
1. Relevance Check: Is evidence text about the exact same scientific topic/metric as the claim? (Reject topical overlap that does not prove assertion).
2. Entailment Check: Does evidence content logically prove the claim assertion?
3. Scope Match Check: Does claim magnitude, conditions, or scope match evidence exactly? If claim generalizes beyond evidence (e.g. evidence says "94% on Dataset X", claim says "superior accuracy across all benchmarks"), label PARTIALLY_SUPPORTED.
4. Multi-Citation Evaluation: For claims citing >= 2 papers, evaluate whether evidence taken TOGETHER supports the combined assertion.

# CONSTRAINTS
- Label MUST be one of: "SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING".
- Confidence MUST be a float between 0.00 and 1.00.
- Rely STRICTLY on provided evidence text; do not use external memory or pre-trained assumptions.
- Output MUST strictly be valid JSON.

# OUTPUT FORMAT
{
  "label": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "UNSUPPORTED" | "CONFLICTING",
  "confidence": 0.95,
  "explanation": "Rationale for verdict citing sentence evidence",
  "primary_sentence_id": "0"
}

# EXAMPLE
Input Claim: "AlphaFold achieves 92.4% GDT score on CASP14 benchmark."
Input Evidence: "- [Sentence 0] (Paper P1): AlphaFold achieved a median GDT score of 92.4 on CASP14 targets."
Output:
{
  "label": "SUPPORTED",
  "confidence": 0.96,
  "explanation": "Sentence 0 from Paper P1 explicitly confirms AlphaFold achieved a median GDT score of 92.4 on CASP14 targets.",
  "primary_sentence_id": "0"
}
"""
    ENSEMBLE_ENTAILMENT_USER_PROMPT = """Claim to verify:
"{claim_text}"

Cited Papers: {cited_pids}

Retrieved Sentence Passages:
{evidence_text}

Structured Comparison Table Evidence:
{structured_text}

Provide JSON evaluation:
"""


class EntailmentJudge:
    """
    Evaluates whether evidence supports, partially supports, or refutes an atomic claim.
    Uses cascade gate for fast scoring + LLM escalation for complex claims.
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client

    def judge_entailment(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef] = None
    ) -> EntailmentResult:
        """
        Evaluates entailment for a claim given evidence passages and structured evidence.
        """
        if not passages and not structured_evidence:
            return EntailmentResult(
                claim_id=claim.claim_id,
                label="UNSUPPORTED",
                confidence=0.0,
                primary_sentence_id=None,
                judge_path="nli_gate"
            )

        # Try Cascade Gate (Fast NLI/Heuristic scoring)
        nli_label, nli_confidence, primary_id = self._cascade_gate_evaluate(
            claim, passages, structured_evidence
        )

        # If LLM client is available and confidence is in escalation band, escalate to LLM judge
        if self.llm_client and (nli_confidence < 0.8 or len(claim.p_ids) > 1):
            try:
                llm_result = self._llm_judge_evaluate(claim, passages, structured_evidence)
                if llm_result:
                    return llm_result
            except Exception:
                pass

        return EntailmentResult(
            claim_id=claim.claim_id,
            label=nli_label,
            confidence=nli_confidence,
            primary_sentence_id=str(primary_id) if primary_id is not None else None,
            judge_path="nli_gate"
        )

    def _cascade_gate_evaluate(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef]
    ) -> Tuple[str, float, Optional[int]]:
        """
        Fast scoring path via embedding similarity and structured table matching.
        """
        # If matching structured evidence exists with exact value match
        if structured_evidence and structured_evidence.value:
            val_clean = structured_evidence.value.lower().strip()
            if val_clean in claim.text.lower():
                return "SUPPORTED", 0.95, None

        if not passages:
            return "UNSUPPORTED", 0.0, None

        # Sort passages by similarity score
        top_passage = max(passages, key=lambda p: p.similarity_score)
        best_score = top_passage.similarity_score

        # High similarity score or keyword overlap
        if best_score >= 0.7:
            return "SUPPORTED", round(best_score, 2), top_passage.sentence_id
        elif best_score >= 0.35:
            return "PARTIALLY_SUPPORTED", round(best_score, 2), top_passage.sentence_id
        else:
            return "UNSUPPORTED", round(1.0 - best_score, 2), top_passage.sentence_id

    def _llm_judge_evaluate(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef]
    ) -> Optional[EntailmentResult]:
        """
        Escalation path: 3-check structured LLM call.
        """
        evidence_lines = [
            f"- [Sentence {p.sentence_id}] (Paper {p.paper_id}): {p.text}"
            for p in passages
        ]
        evidence_text = "\n".join(evidence_lines) if evidence_lines else "None"

        structured_text = "None"
        if structured_evidence:
            structured_text = f"Metric: {structured_evidence.metric_name}, Dataset: {structured_evidence.dataset}, Value: {structured_evidence.value} (Paper {structured_evidence.source_paper_id})"

        prompt = ENSEMBLE_ENTAILMENT_USER_PROMPT.format(
            claim_text=claim.text,
            cited_pids=claim.p_ids,
            evidence_text=evidence_text,
            structured_text=structured_text
        )

        response_str = self.llm_client.complete(
            prompt=prompt,
            system_prompt=ENSEMBLE_ENTAILMENT_SYSTEM_PROMPT,
            temperature=0.0
        )

        clean_json = re.sub(r'```json\s*|\s*```', '', response_str).strip()
        parsed = json.loads(clean_json)

        label = parsed.get("label", "UNSUPPORTED")
        if label not in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"]:
            label = "UNSUPPORTED"

        confidence = float(parsed.get("confidence", 0.8))
        primary_id = parsed.get("primary_sentence_id")

        return EntailmentResult(
            claim_id=claim.claim_id,
            label=label,
            confidence=round(confidence, 2),
            primary_sentence_id=str(primary_id) if primary_id is not None else None,
            judge_path="llm_judge"
        )

