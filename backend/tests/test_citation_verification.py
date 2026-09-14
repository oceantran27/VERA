from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.models import Claim, CitationVerdict, RhetoricalType
from app.services.citation_verification import CitationVerificationAgent

pytestmark = pytest.mark.anyio


def _claim(paper_id: str, text: str) -> Claim:
    return Claim(paper_id=paper_id, text=text, rhetorical_type=RhetoricalType.OWN_FINDING)


class FakeEmbedder:
    def __init__(self, vector_by_text: dict[str, list[float]]) -> None:
        self.enabled = True
        self._vector_by_text = vector_by_text

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_by_text[text] for text in texts]


def _validator_returning(verdict: str, confidence: float = 0.9) -> AsyncMock:
    validator = AsyncMock()
    validator.verify_claim.return_value = SimpleNamespace(
        verdict=verdict, confidence=confidence, evidence_snippet="evidence"
    )
    return validator


async def test_unknown_label_is_neutral_without_calling_validator() -> None:
    validator = _validator_returning("SUPPORTS")
    agent = CitationVerificationAgent(embedder=None, validator=validator)

    result = await agent._verify_one("R9", None, "Some sentence.", [])

    assert result.verdict == CitationVerdict.NEUTRAL
    assert validator.verify_claim.call_count == 0


async def test_paper_with_no_claims_is_neutral_without_calling_validator() -> None:
    validator = _validator_returning("SUPPORTS")
    agent = CitationVerificationAgent(embedder=None, validator=validator)

    result = await agent._verify_one("R1", "p1", "Some sentence.", [])

    assert result.verdict == CitationVerdict.NEUTRAL
    assert validator.verify_claim.call_count == 0


async def test_single_claim_is_used_directly_as_premise() -> None:
    validator = _validator_returning("SUPPORTS")
    agent = CitationVerificationAgent(embedder=None, validator=validator)
    claim = _claim("p1", "BERT improves accuracy on GLUE.")

    result = await agent._verify_one("R1", "p1", "BERT is effective.", [claim])

    assert result.verdict == CitationVerdict.SUPPORTS
    validator.verify_claim.assert_called_once_with(
        premise="BERT improves accuracy on GLUE.", hypothesis="BERT is effective.", exemplars=[]
    )


async def test_low_similarity_skips_llm_call_entirely() -> None:
    validator = _validator_returning("SUPPORTS")
    embedder = FakeEmbedder(
        {
            "The sentence.": [1.0, 0.0],
            "Claim A": [0.0, 1.0],
            "Claim B": [0.0, 1.0],
        }
    )
    agent = CitationVerificationAgent(embedder=embedder, validator=validator)
    claims = [_claim("p1", "Claim A"), _claim("p1", "Claim B")]

    result = await agent._verify_one("R1", "p1", "The sentence.", claims)

    assert result.verdict == CitationVerdict.NEUTRAL
    assert validator.verify_claim.call_count == 0


async def test_high_similarity_selects_top_k_claims_as_premise() -> None:
    validator = _validator_returning("SUPPORTS")
    embedder = FakeEmbedder(
        {
            "The sentence.": [1.0, 0.0],
            "Best match": [0.99, 0.01],
            "Second best": [0.9, 0.1],
            "Irrelevant": [0.0, 1.0],
        }
    )
    agent = CitationVerificationAgent(embedder=embedder, validator=validator)
    claims = [_claim("p1", "Irrelevant"), _claim("p1", "Best match"), _claim("p1", "Second best")]

    result = await agent._verify_one("R1", "p1", "The sentence.", claims)

    assert result.verdict == CitationVerdict.SUPPORTS
    call_kwargs = validator.verify_claim.call_args.kwargs
    assert call_kwargs["premise"] == "Best match\nSecond best"


async def test_no_embedder_falls_back_to_joining_all_claims() -> None:
    validator = _validator_returning("SUPPORTS")
    agent = CitationVerificationAgent(embedder=None, validator=validator)
    claims = [_claim("p1", "Claim A"), _claim("p1", "Claim B")]

    await agent._verify_one("R1", "p1", "The sentence.", claims)

    call_kwargs = validator.verify_claim.call_args.kwargs
    assert call_kwargs["premise"] == "Claim A\nClaim B"


async def test_run_computes_precision_and_recall_across_sentences() -> None:
    markdown = (
        "BERT improves accuracy [R1]. "
        "Federated learning remains unproven [R2].\n\n"
        "## References\n- [R1] Paper One.\n- [R2] Paper Two."
    )
    claims = [_claim("p1", "BERT improves accuracy.")]
    label_to_paper_id = {"R1": "p1", "R2": "p2"}

    async def fake_verify(label, paper_id, sentence_text, paper_claims):
        from app.models import CitationVerification

        verdict = CitationVerdict.SUPPORTS if label == "R1" else CitationVerdict.NEUTRAL
        return CitationVerification(
            label=label, paper_id=paper_id or "", sentence=sentence_text, verdict=verdict, confidence=0.9
        )

    agent = CitationVerificationAgent(embedder=None, validator=AsyncMock())
    agent._verify_one = fake_verify  # bypass NLI plumbing, test aggregation only

    report = await agent.run(markdown, claims, label_to_paper_id)

    assert len(report.verifications) == 2
    # 1 SUPPORTS out of 2 total attributions -> precision 0.5
    assert report.citation_precision == 0.5
    # 1 sentence (out of 2 cited sentences) has >=1 SUPPORTS -> recall 0.5
    assert report.citation_recall == 0.5
