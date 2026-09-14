from __future__ import annotations

import asyncio
import os
from collections import Counter
from typing import Literal, Optional

import litellm
from pydantic import BaseModel, Field

from app.config import Settings
from app.evaluation.exemplar_store import ExemplarItem
from app.llm import parse_json_payload


class VeriFactCoTOutput(BaseModel):
    step1_claim_breakdown: str = Field(
        ..., description="Deconstruction of factual claims in the hypothesis."
    )
    step2_evidence_extraction: str = Field(
        ..., description="Relevant sentences or quotes extracted from the premise."
    )
    step3_entailment_reasoning: str = Field(
        ..., description="Step-by-step reasoning assessing entailment or contradiction."
    )
    verdict: Literal["SUPPORTS", "CONTRADICTS", "NEUTRAL"] = Field(
        ..., description="Final NLI verdict."
    )
    confidence: float = Field(
        ..., description="Confidence score of the verdict between 0.0 and 1.0."
    )
    evidence_snippet: str = Field(
        default="", description="Key excerpt from the premise supporting the verdict."
    )


def _format_exemplar_block(exemplars: list[ExemplarItem]) -> str:
    if not exemplars:
        return ""
    lines = ["\n### Exemplars for Reference:"]
    for idx, ex in enumerate(exemplars, start=1):
        lines.append(f"\nExample {idx}:")
        lines.append(f"Premise: {ex.premise}")
        lines.append(f"Hypothesis: {ex.hypothesis}")
        lines.append(f"Verdict: {ex.verdict}")
        lines.append(f"Reasoning: {ex.reasoning}")
    return "\n".join(lines)


def build_verification_prompt(
    premise: str,
    hypothesis: str,
    exemplars: list[ExemplarItem],
) -> str:
    exemplar_text = _format_exemplar_block(exemplars)
    return f"""You are an expert scientific reviewer acting as an NLI Context Validator.
Determine whether the Premise (scientific paper title and abstract) SUPPORTS, CONTRADICTS, or is NEUTRAL to the Hypothesis (a claim cited in a research report).

Definitions:
- SUPPORTS: The Premise provides direct evidence or logically entails the Hypothesis.
- CONTRADICTS: The Premise directly refutes, conflicts with, or provides opposite findings to the Hypothesis.
- NEUTRAL: The Premise does not provide sufficient evidence to support or refute the Hypothesis.

You MUST follow the VeriFact-CoT (Verified Factual Chain-of-Thought) methodology:
1. Claim Breakdown: Identify the factual core claim in the Hypothesis.
2. Evidence Extraction: Extract relevant quotes/evidence from the Premise.
3. Entailment Reasoning: Analyze logically whether the extracted evidence supports, contradicts, or is neutral.
4. Verdict & Confidence: Conclude with verdict ("SUPPORTS", "CONTRADICTS", or "NEUTRAL") and confidence (0.0 to 1.0).
{exemplar_text}

### Now evaluate this target pair:
Premise:
{premise}

Hypothesis:
{hypothesis}

Output strictly valid JSON matching this schema:
{{
  "step1_claim_breakdown": "<factual claims in hypothesis>",
  "step2_evidence_extraction": "<relevant quote from premise or None>",
  "step3_entailment_reasoning": "<step-by-step reasoning assessing support or contradiction>",
  "verdict": "SUPPORTS",
  "confidence": 0.95,
  "evidence_snippet": "<quote or None>"
}}
Note: "verdict" MUST be one of "SUPPORTS", "CONTRADICTS", or "NEUTRAL".
"""


def _clean_and_parse_cot_json(raw_text: str) -> VeriFactCoTOutput:
    """Clean markdown formatting and parse JSON into VeriFactCoTOutput."""
    import json
    import re

    try:
        import json_repair
    except ImportError:
        json_repair = None

    text = raw_text.strip()
    # Strip markdown code fences if present
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model output did not contain JSON: {raw_text}")

    json_str = text[start : end + 1]

    payload = None
    try:
        payload = json.loads(json_str, strict=False)
    except Exception:
        if json_repair is not None:
            try:
                payload = json_repair.loads(json_str)
            except Exception:
                payload = None

        if payload is None:
            # Fallback: clean invalid escape sequences and trailing commas
            cleaned = re.sub(r'\\(?![/"\\bfnrt]|u[0-9a-fA-F]{4})', r'\\\\', json_str)
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*]", "]", cleaned)
            payload = json.loads(cleaned, strict=False)

    # Normalize string fields (convert None or non-string values to string)
    for str_field in ["step1_claim_breakdown", "step2_evidence_extraction", "step3_entailment_reasoning", "evidence_snippet"]:
        val = payload.get(str_field)
        if val is None:
            payload[str_field] = ""
        elif not isinstance(val, str):
            payload[str_field] = str(val)

    # Normalize verdict
    raw_verdict = str(payload.get("verdict", "")).strip().upper()
    if "CONTRADICT" in raw_verdict:
        normalized_verdict = "CONTRADICTS"
    elif "SUPPORT" in raw_verdict:
        normalized_verdict = "SUPPORTS"
    elif "NEUTRAL" in raw_verdict:
        normalized_verdict = "NEUTRAL"
    else:
        normalized_verdict = "NEUTRAL"

    payload["verdict"] = normalized_verdict

    # Normalize confidence
    try:
        payload["confidence"] = float(payload.get("confidence", 0.9))
    except (ValueError, TypeError):
        payload["confidence"] = 0.9

    return VeriFactCoTOutput.model_validate(payload)


class ContextValidatorEngine:
    """VeriFact-CoT Context Validator with bounded concurrency.

    Default judge model is gemini/gemini-2.5-flash (rq1_spec.md §10 principle 4 /
    OI-1): the judge must be a different model family from the generation model
    (Settings.llm_model default gpt-4.1-mini) to avoid self-preference bias.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model: str = "gemini/gemini-2.5-flash",
        concurrency_limit: int = 5,
        request_delay: float = 0.2,
    ) -> None:
        self.settings = settings or Settings()
        self.model = model
        if "gemini" in self.model:
            self.api_key = (
                self.settings.gemini_api_key
                or os.getenv("GEMINI_API_KEY")
                or self.settings.llm_api_key
            )
            self.api_base = None
        else:
            self.api_key = self.settings.llm_api_key
            self.api_base = self.settings.llm_base_url
        self.semaphore = asyncio.Semaphore(concurrency_limit)
        self.request_delay = request_delay

    async def _execute_single_call(
        self,
        prompt: str,
        temperature: float = 0.0,
    ) -> VeriFactCoTOutput:
        async with self.semaphore:
            if self.request_delay > 0:
                await asyncio.sleep(self.request_delay)
            try:
                # Direct call to litellm. Only default to the openai/ provider prefix
                # when the caller passed a bare model name with no provider of its own
                # (e.g. "gpt-4.1-mini") — a caller-qualified model string like
                # "gemini/gemini-2.5-flash" must be respected as-is (OI-1, rq1_spec.md).
                model_str = self.model
                if "/" not in model_str:
                    model_str = f"openai/{model_str}"

                response = await litellm.acompletion(
                    model=model_str,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a scientific context validator. Output strictly valid JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    api_key=self.api_key,
                    api_base=self.api_base,
                )
                content = response.choices[0].message.content
                return _clean_and_parse_cot_json(content)
            except Exception as exc:
                # Per design agreement: crash immediately on exception to ensure integrity
                raise RuntimeError(
                    f"ContextValidatorEngine failed during LLM call: {exc}"
                ) from exc

    async def verify_claim(
        self,
        premise: str,
        hypothesis: str,
        exemplars: list[ExemplarItem],
    ) -> VeriFactCoTOutput:
        """Verify a hypothesis against a premise using VeriFact-CoT and 3-pass voting for edge cases."""
        prompt = build_verification_prompt(premise, hypothesis, exemplars)
        initial_result = await self._execute_single_call(prompt, temperature=0.0)

        # Majority Voting trigger: confidence < 0.7 or CONTRADICTS
        if initial_result.confidence < 0.7 or initial_result.verdict == "CONTRADICTS":
            passes = await asyncio.gather(
                self._execute_single_call(prompt, temperature=0.3),
                self._execute_single_call(prompt, temperature=0.3),
                self._execute_single_call(prompt, temperature=0.3),
            )
            all_passes = [initial_result] + list(passes)
            verdicts = [p.verdict for p in all_passes]
            counter = Counter(verdicts)
            majority_verdict, _ = counter.most_common(1)[0]

            matching_confidences = [
                p.confidence for p in all_passes if p.verdict == majority_verdict
            ]
            avg_confidence = sum(matching_confidences) / len(matching_confidences)

            # Pick the best reasoning for the majority verdict
            best_pass = next(p for p in all_passes if p.verdict == majority_verdict)
            return VeriFactCoTOutput(
                step1_claim_breakdown=best_pass.step1_claim_breakdown,
                step2_evidence_extraction=best_pass.step2_evidence_extraction,
                step3_entailment_reasoning=(
                    f"[Majority Vote: {counter[majority_verdict]}/{len(all_passes)} passes] "
                    f"{best_pass.step3_entailment_reasoning}"
                ),
                verdict=majority_verdict,
                confidence=round(avg_confidence, 3),
                evidence_snippet=best_pass.evidence_snippet,
            )

        return initial_result
