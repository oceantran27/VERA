"""
Step 1: Claim Segmenter & Decontextualizer.
Splits narrative prose into atomic, self-contained, testable scientific claims while filtering speculative statements.
"""
import uuid
import json
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from app.modules.verification.schemas import AtomicClaim, ProcessContext
from app.modules.verification.exceptions import ClaimDecontextualizationError
from app.infrastructure.llm.llm_client import LLMClient
from app.config import settings


from app.infrastructure.llm.prompt_loader import load_prompt

try:
    DECONTEXTUALIZATION_SYSTEM_PROMPT = load_prompt("verification/decontextualization_system.txt")
    DECONTEXTUALIZATION_USER_PROMPT = load_prompt("verification/decontextualization_user.txt")
except Exception:
    DECONTEXTUALIZATION_SYSTEM_PROMPT = """
# ROLE
You are VERA's Lead Scientific Claim Decontextualization Specialist, an expert AI agent skilled in extracting precise, atomic, self-contained scientific assertions from synthesized literature reviews.

# CONTEXT
You are processing synthesized prose generated from multiple academic paper abstracts. Sentences contain inline citation markers like [P1], [P2]. Some sentences combine multiple facts, use ambiguous pronouns (e.g. 'this model', 'they'), or express speculative editorial framing.

# TASK
1. Decompose multi-fact sentences into individual atomic scientific claims (one checkable fact per claim).
2. Filter OUT pure speculation, subjective opinions, hedged predictions (e.g. 'might suggest that', 'future work could'), or editorial framing.
3. Decontextualize each claim: replace pronouns ('this method', 'their model', 'they') with concrete entity names mentioned in the context.
4. Preserve exact [P_id] citation associations for each generated claim.

# CONSTRAINTS
- DO NOT invent facts or change numerical values or benchmark names.
- DO NOT output speculative or hedged statements.
- Output MUST strictly be valid JSON without markdown wrapping or conversational text.

# OUTPUT FORMAT
{
  "claims": [
    {
      "text": "Self-contained atomic claim text with concrete entity names",
      "p_ids": ["P1"],
      "is_speculative": false
    }
  ]
}

# EXAMPLE
Input: "[1] AlphaFold predicts 3D protein structures with 92.4% accuracy on CASP14 [P1], and future work might extend this approach to RNA folding [P1]."
Output:
{
  "claims": [
    {
      "text": "AlphaFold predicts 3D protein structures with 92.4% accuracy on the CASP14 benchmark.",
      "p_ids": ["P1"],
      "is_speculative": false
    }
  ]
}
"""
    DECONTEXTUALIZATION_USER_PROMPT = """Extract atomic self-contained claims from the following narrative sentences.

Narrative Input:
{narrative_text}

Available Paper Mapping for Context:
{paper_context}

Return JSON with format:
{{
  "claims": [
    {{
      "text": "Decontextualized self-contained claim text",
      "p_ids": ["P1"],
      "is_speculative": false
    }}
  ]
}}
"""


class ClaimDecontextualizer:
    """
    Decomposes narrative text into atomic self-contained testable claims.
    """

    SPECULATIVE_KEYWORDS = [
        "might suggest", "could suggest", "may suggest", "might indicate",
        "could indicate", "may indicate", "future work", "remains to be seen",
        "speculate", "hypothesize that"
    ]

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client

    def is_speculative(self, text: str) -> bool:
        """
        Rule-based check for speculative/hedged statements.
        """
        text_lower = text.lower()
        return any(kw in text_lower for kw in self.SPECULATIVE_KEYWORDS)

    def decontextualize(
        self,
        valid_sentences: List[Any],
        process_context: ProcessContext
    ) -> List[AtomicClaim]:
        """
        Decomposes valid narrative sentences into atomic claims for a given process_id.
        """
        claims: List[AtomicClaim] = []

        if not valid_sentences:
            return claims

        # Prepare narrative payload
        narrative_lines = []
        for idx, s in enumerate(valid_sentences):
            sentence_text = getattr(s, "sentence_text", None) or (
                s.get("sentence_text") if isinstance(s, dict) else str(s)
            )
            cited_refs = getattr(s, "cited_paper_refs", None) or (
                s.get("cited_paper_refs") if isinstance(s, dict) else []
            )
            narrative_lines.append(f"[{idx+1}] {sentence_text} (cited: {cited_refs})")

        narrative_text = "\n".join(narrative_lines)
        paper_context = json.dumps(process_context.paper_ref_map)

        if self.llm_client:
            try:
                prompt = DECONTEXTUALIZATION_USER_PROMPT.format(
                    narrative_text=narrative_text,
                    paper_context=paper_context
                )
                response_str = self.llm_client.complete(
                    prompt=prompt,
                    system_prompt=DECONTEXTUALIZATION_SYSTEM_PROMPT,
                    temperature=0.0
                )
                # Parse JSON
                clean_json = re.sub(r'```json\s*|\s*```', '', response_str).strip()
                parsed = json.loads(clean_json)
                
                raw_claims = parsed.get("claims", [])
                for item in raw_claims:
                    text = item.get("text", "").strip()
                    p_ids = item.get("p_ids", [])
                    is_spec = item.get("is_speculative", False) or self.is_speculative(text)

                    if not text or is_spec:
                        continue

                    claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{uuid.uuid4().hex[:8]}",
                            process_id=process_context.process_id,
                            text=text,
                            p_ids=p_ids,
                            original_sentence=narrative_text
                        )
                    )
                return claims
            except Exception as e:
                # If LLM call fails, raise ClaimDecontextualizationError or fallback
                pass

        # Rule-based fallback if no LLM client or call fails (deterministic sentence splitting)
        for idx, s in enumerate(valid_sentences):
            sentence_text = getattr(s, "sentence_text", None) or (
                s.get("sentence_text") if isinstance(s, dict) else str(s)
            )
            cited_refs = getattr(s, "cited_paper_refs", None) or (
                s.get("cited_paper_refs") if isinstance(s, dict) else []
            )

            # Strip citation brackets [P1] from text
            clean_text = re.sub(r'\[P\d+\]', '', sentence_text).strip()

            if self.is_speculative(clean_text) or not clean_text:
                continue

            claims.append(
                AtomicClaim(
                    claim_id=f"claim_{idx+1}_{uuid.uuid4().hex[:4]}",
                    process_id=process_context.process_id,
                    text=clean_text,
                    p_ids=cited_refs,
                    original_sentence=sentence_text
                )
            )

        return claims


# Alias for backward compatibility
ClaimSegmenter = ClaimDecontextualizer

