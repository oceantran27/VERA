"""RQ1 Sprint 8: CitationVerificationAgent — post-hoc semantic verification pass
(rq1_spec.md §9.3), distinct from Sprint 7's cheap structural flag
(`_flag_untraceable_citations` in pipeline.py, which only checks "does this paper have
ANY claim in the graph"). This agent checks whether the SPECIFIC cited sentence is
actually entailed by the SPECIFIC claim(s) of the cited paper.

Premise = structured Claim.text (extraction-agent output), not raw
Title+Abstract — the exact fix Root Cause 1 (baseline_evaluation_review.md) and OI-1
call for. Judge model is gemini/gemini-2.5-flash via the existing ContextValidatorEngine
(NOT gpt-4.1-mini, the generation model — avoids self-preference bias per rq1_spec.md §1).

Flag-only: never mutates the generated markdown (OI-2 precedent, matches Sprint 7's
citation_flags). Verifier self-accuracy evaluation (item 4 of the roadmap) is deferred —
it needs a known-bad-citation gold test set, which nothing here fabricates.
"""

from __future__ import annotations

from typing import Optional

from app.embeddings import EmbeddingService
from app.evaluation.context_validator import ContextValidatorEngine
from app.models import Claim, CitationVerdict, CitationVerification, CitationVerificationReport
from app.utils.sentence_tokenizer import split_scientific_sentences

_TOP_K = 2
_SIMILARITY_FLOOR = 0.5


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class CitationVerificationAgent:
    def __init__(
        self,
        embedder: Optional[EmbeddingService] = None,
        validator: Optional[ContextValidatorEngine] = None,
    ) -> None:
        self.embedder = embedder
        self.validator = validator or ContextValidatorEngine(model="gemini/gemini-2.5-flash")

    async def run(self, markdown: str, claims: list[Claim], label_to_paper_id: dict[str, str]) -> CitationVerificationReport:
        body = markdown.split("## References", 1)[0]
        sentences = split_scientific_sentences(body)

        claims_by_paper: dict[str, list[Claim]] = {}
        for claim in claims:
            claims_by_paper.setdefault(claim.paper_id, []).append(claim)

        verifications: list[CitationVerification] = []
        cited_sentence_count = 0
        supported_sentence_count = 0

        for sentence in sentences:
            if not sentence.citation_labels:
                continue
            cited_sentence_count += 1
            sentence_verifications = []
            for label in sentence.citation_labels:
                paper_id = label_to_paper_id.get(label)
                paper_claims = claims_by_paper.get(paper_id, []) if paper_id else []
                sentence_verifications.append(
                    await self._verify_one(label, paper_id, sentence.clean_text, paper_claims)
                )
            verifications.extend(sentence_verifications)
            if any(v.verdict == CitationVerdict.SUPPORTS for v in sentence_verifications):
                supported_sentence_count += 1

        total_attributions = len(verifications)
        supported_attributions = sum(1 for v in verifications if v.verdict == CitationVerdict.SUPPORTS)
        citation_precision = (supported_attributions / total_attributions) if total_attributions else 0.0
        citation_recall = (supported_sentence_count / cited_sentence_count) if cited_sentence_count else 0.0

        return CitationVerificationReport(
            verifications=verifications,
            citation_precision=round(citation_precision, 4),
            citation_recall=round(citation_recall, 4),
        )

    async def _verify_one(
        self, label: str, paper_id: Optional[str], sentence_text: str, paper_claims: list[Claim]
    ) -> CitationVerification:
        if paper_id is None:
            return CitationVerification(
                label=label,
                paper_id="",
                sentence=sentence_text,
                verdict=CitationVerdict.NEUTRAL,
                confidence=1.0,
                evidence_snippet="Citation label does not map to any paper in the bibliography.",
            )
        if not paper_claims:
            return CitationVerification(
                label=label,
                paper_id=paper_id,
                sentence=sentence_text,
                verdict=CitationVerdict.NEUTRAL,
                confidence=1.0,
                evidence_snippet="Cited paper has no claim in the evidence graph.",
            )

        premise_text = await self._select_premise_text(sentence_text, paper_claims)
        if premise_text is None:
            return CitationVerification(
                label=label,
                paper_id=paper_id,
                sentence=sentence_text,
                verdict=CitationVerdict.NEUTRAL,
                confidence=1.0,
                evidence_snippet="No claim in the graph is similar enough to this sentence.",
            )

        result = await self.validator.verify_claim(premise=premise_text, hypothesis=sentence_text, exemplars=[])
        return CitationVerification(
            label=label,
            paper_id=paper_id,
            sentence=sentence_text,
            verdict=CitationVerdict(result.verdict),
            confidence=result.confidence,
            evidence_snippet=result.evidence_snippet,
        )

    async def _select_premise_text(self, sentence_text: str, paper_claims: list[Claim]) -> Optional[str]:
        """Top-k (k=2) embedding-similarity selection: avoids diluting the NLI premise
        with a paper's unrelated claims. If even the best match is below the floor,
        skip the LLM call entirely and let the caller assign NEUTRAL directly.
        """

        if len(paper_claims) == 1:
            return paper_claims[0].text
        if self.embedder is None or not self.embedder.enabled:
            # No embedder configured — fall back to every claim of the paper (bounded
            # by that paper's own claim count, typically small).
            return "\n".join(claim.text for claim in paper_claims)

        vectors = await self.embedder.embed_texts([sentence_text] + [claim.text for claim in paper_claims])
        sentence_vector, claim_vectors = vectors[0], vectors[1:]
        scored = sorted(
            zip(paper_claims, claim_vectors),
            key=lambda pair: _cosine_similarity(sentence_vector, pair[1]),
            reverse=True,
        )
        top = scored[:_TOP_K]
        if _cosine_similarity(sentence_vector, top[0][1]) < _SIMILARITY_FLOOR:
            return None
        selected = [claim for claim, vector in top if _cosine_similarity(sentence_vector, vector) >= _SIMILARITY_FLOOR]
        return "\n".join(claim.text for claim in selected)
