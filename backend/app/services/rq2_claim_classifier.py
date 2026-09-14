"""RQ2 Sprint 4: Gemini-powered pairwise claim-relation classifier (rq2_spec.md §6.3).

Raw litellm calls (not dspy.Predict) — mirrors app/evaluation/context_validator.py's
style, since this is a judge/classifier component being compared across prompting
techniques (the RQ2 research object), not a dspy pipeline generation agent.
"""

from __future__ import annotations

import asyncio
import os
from collections import Counter
from typing import Optional

import litellm
from pydantic import BaseModel

from app.config import Settings
from app.llm import parse_json_payload
from app.models import ClaimPair, ClaimRelationEnum, ClaimRelationPrediction

# PLACEHOLDER Fixed Few-Shot exemplars (rq2_spec.md §6.3, §1 Global Constraints).
# Hand-written for now to unblock the pipeline; must be replaced with exemplars
# curated from real ClaimFlow CS/AI data (mapped via ClaimFlowAdapter) before these
# numbers are used for evaluation.
_FIXED_FEW_SHOT_EXAMPLES = [
    {
        "claim_a": "Our transformer-based model achieves 92.3% accuracy on the SST-2 sentiment benchmark.",
        "claim_b": "A prior CNN-based model achieves 89.1% accuracy on the same SST-2 benchmark.",
        "concept": "SST-2 sentiment classification accuracy",
        "label": "SUPPORTS",
        "reasoning": (
            "Both claims report accuracy on the identical benchmark and setup; the second is "
            "consistent with the first and no scope difference is claimed."
        ),
    },
    {
        "claim_a": "Fine-tuning with RLHF improves helpfulness ratings by 18% under protocol P.",
        "claim_b": "Fine-tuning with RLHF does not change helpfulness ratings under protocol P.",
        "concept": "RLHF effect on helpfulness ratings",
        "label": "CONTRADICTS",
        "reasoning": (
            "Same scope/setup (same technique, same evaluation protocol P), but opposite "
            "conclusions about effect size — a direct contradiction, not a scope difference."
        ),
    },
    {
        "claim_a": "Our method improves BLEU score on WMT14 English-German translation.",
        "claim_b": (
            "A follow-up method improves BLEU score on the larger, noisier WMT19 "
            "English-German dataset using the same architecture."
        ),
        "concept": "BLEU improvement via architecture X",
        "label": "EXTENDS",
        "reasoning": (
            "Different dataset/scope (WMT14 vs WMT19) — per the CONTRADICTS-vs-EXTENDS "
            "guideline (Jiang & de Marneffe 2022), a scope/setup difference means EXTENDS, "
            "not CONTRADICTS, even though results could superficially look different."
        ),
    },
    {
        "claim_a": "We use a ResNet-50 backbone pretrained on ImageNet.",
        "claim_b": "Our evaluation dataset contains 10,000 hand-labeled medical images.",
        "concept": "model architecture",
        "label": "UNRELATED",
        "reasoning": (
            "The two claims describe unrelated aspects (backbone architecture vs. a separate "
            "dataset) with no meaningful relation beyond the candidate-generation concept tag."
        ),
    },
]


class _ClassifierOutputSchema(BaseModel):
    predicted_label: ClaimRelationEnum
    confidence: float
    reasoning: str


def _build_prompt(pair: ClaimPair) -> str:
    exemplar_lines = ["### Fixed Few-Shot Exemplars:"]
    for example in _FIXED_FEW_SHOT_EXAMPLES:
        exemplar_lines.append(
            f"\nClaim A: {example['claim_a']}\nClaim B: {example['claim_b']}\n"
            f"Concept: {example['concept']}\nLabel: {example['label']}\nReasoning: {example['reasoning']}"
        )
    exemplar_block = "\n".join(exemplar_lines)
    return f"""You are a scientific claim-relation classifier.
Given two claims (Claim A, Claim B) that share the scientific concept below, classify
their relationship as exactly one of: SUPPORTS, CONTRADICTS, EXTENDS, UNRELATED.

Definitions:
- SUPPORTS: Claim B corroborates/reinforces Claim A (or vice versa) under the same scope/setup.
- CONTRADICTS: Claim A and Claim B have the SAME scope/setup (same experimental setting,
  dataset, or subject) but reach directly OPPOSING conclusions.
- EXTENDS: Claim A and Claim B differ in scope/setup (different dataset, different
  experimental setting, different subject) — use EXTENDS even if the surface conclusions
  look opposite, per the hard annotation rule below.
- UNRELATED: The two claims share no meaningful relation beyond the shared concept tag.

Hard annotation rule (Jiang & de Marneffe, TACL 2022): if the two claims differ in
experimental setup, dataset, subject, or scope, label EXTENDS — reserve CONTRADICTS
strictly for same-scope, directly opposing conclusions.

{exemplar_block}

### Now classify this pair:
Concept: {pair.concept}
Claim A: {pair.claim_a}
Claim B: {pair.claim_b}

Output strictly valid JSON:
{{"predicted_label": "SUPPORTS"|"CONTRADICTS"|"EXTENDS"|"UNRELATED", "confidence": 0.0-1.0, "reasoning": "..."}}
"""


class RQ2ClaimClassifier:
    """Two-tier pairwise claim-relation classifier: Fixed Few-Shot zero-shot-CoT first
    pass; low-confidence cases escalate to self-consistency majority voting. Mirrors
    ContextValidatorEngine's escalation pattern (app/evaluation/context_validator.py).
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model: str = "gemini-2.5-flash",
        concurrency_limit: int = 5,
        confidence_escalation_threshold: float = 0.7,
    ) -> None:
        self.settings = settings or Settings()
        self.model = model if model.startswith("gemini/") else f"gemini/{model}"
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.confidence_escalation_threshold = confidence_escalation_threshold

    async def _execute_single_call(self, pair: ClaimPair, temperature: float) -> _ClassifierOutputSchema:
        async with self.semaphore:
            response = await litellm.acompletion(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a scientific claim-relation classifier. Output strictly valid JSON.",
                    },
                    {"role": "user", "content": _build_prompt(pair)},
                ],
                temperature=temperature,
                api_key=self.api_key,
            )
            content = response.choices[0].message.content
            return parse_json_payload(content, _ClassifierOutputSchema)

    async def classify(self, pair: ClaimPair) -> ClaimRelationPrediction:
        initial = await self._execute_single_call(pair, temperature=0.0)

        if initial.confidence >= self.confidence_escalation_threshold:
            return ClaimRelationPrediction(
                pair=pair,
                predicted_label=initial.predicted_label,
                confidence=initial.confidence,
                reasoning=initial.reasoning,
            )

        extra_passes = await asyncio.gather(
            self._execute_single_call(pair, temperature=0.5),
            self._execute_single_call(pair, temperature=0.5),
        )
        all_passes = [initial] + list(extra_passes)
        majority_label, vote_count = Counter(p.predicted_label for p in all_passes).most_common(1)[0]
        matching = [p for p in all_passes if p.predicted_label == majority_label]
        avg_confidence = sum(p.confidence for p in matching) / len(matching)
        best = matching[0]
        return ClaimRelationPrediction(
            pair=pair,
            predicted_label=majority_label,
            confidence=round(avg_confidence, 3),
            reasoning=f"[Self-consistency majority: {vote_count}/{len(all_passes)}] {best.reasoning}",
        )
