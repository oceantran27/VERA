from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.evaluation.context_validator import (
    ContextValidatorEngine,
    VeriFactCoTOutput,
    build_verification_prompt,
)
from app.evaluation.eval_models import (
    ParsedSentence,
    SemanticReliabilityScores,
    SentenceAttributionEval,
    SingleCitationAttribution,
)
from app.evaluation.exemplar_store import (
    ExemplarItem,
    VectorExemplarStore,
    _cosine_similarity,
)
from app.evaluation.semantic_checker import (
    _evaluate_single_sentence,
    evaluate_full_report,
    evaluate_semantic_reliability,
)
from app.models import Paper, ReportReference, ResearchReport, SynthesisOutput


def test_cosine_similarity_computation():
    """Test cosine similarity calculation with known vectors."""
    assert _cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert abs(_cosine_similarity([1.0, 1.0], [1.0, 0.0]) - 0.7071) < 0.001
    assert _cosine_similarity([], []) == 0.0


def test_exemplar_store_load():
    """Test that exemplar store loads JSON data files correctly."""
    store = VectorExemplarStore()
    items = store.load_exemplars()
    assert len(items) >= 12  # 6 CS + 6 Biomed
    cs_items = [i for i in items if i.domain == "cs"]
    biomed_items = [i for i in items if i.domain == "biomed"]
    assert len(cs_items) >= 6
    assert len(biomed_items) >= 6

    # Verify verdicts are present
    verdicts = {i.verdict for i in items}
    assert "SUPPORTS" in verdicts
    assert "CONTRADICTS" in verdicts
    assert "NEUTRAL" in verdicts


@pytest.mark.anyio
async def test_exemplar_store_retrieval_mocked():
    """Test top-k exemplar retrieval with mocked embeddings."""
    mock_embedder = MagicMock()
    # 2 exemplars, vectors [1, 0] and [0, 1]
    mock_embedder.embed_texts = AsyncMock(
        side_effect=[
            [[1.0, 0.0], [0.0, 1.0]],  # initialization
            [[0.9, 0.1]],              # query
        ]
    )

    store = VectorExemplarStore(embedder=mock_embedder)
    store.exemplars = [
        ExemplarItem(id="1", domain="cs", premise="p1", hypothesis="h1", verdict="SUPPORTS", reasoning="r1"),
        ExemplarItem(id="2", domain="cs", premise="p2", hypothesis="h2", verdict="NEUTRAL", reasoning="r2"),
    ]

    top_k = await store.get_top_k_exemplars("query", k=1)
    assert len(top_k) == 1
    assert top_k[0].id == "1"


def test_build_verification_prompt():
    """Test formatting of verification prompt."""
    exemplars = [
        ExemplarItem(
            id="e1",
            domain="cs",
            premise="P1",
            hypothesis="H1",
            verdict="SUPPORTS",
            reasoning="R1",
        )
    ]
    prompt = build_verification_prompt("Paper premise", "Claim hypothesis", exemplars)
    assert "Paper premise" in prompt
    assert "Claim hypothesis" in prompt
    assert "VeriFact-CoT" in prompt
    assert "Example 1:" in prompt


@pytest.mark.anyio
async def test_context_validator_supports_no_voting():
    """Test standard SUPPORTS verdict with high confidence (no voting required)."""
    validator = ContextValidatorEngine(model="gpt-4.1-mini", request_delay=0.0)

    mock_output = VeriFactCoTOutput(
        step1_claim_breakdown="Claim",
        step2_evidence_extraction="Evidence",
        step3_entailment_reasoning="Entailment",
        verdict="SUPPORTS",
        confidence=0.95,
        evidence_snippet="Quote",
    )

    with patch.object(validator, "_execute_single_call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = mock_output
        result = await validator.verify_claim("premise", "hypothesis", [])

        assert result.verdict == "SUPPORTS"
        assert result.confidence == 0.95
        assert mock_call.call_count == 1  # No majority voting triggered


@pytest.mark.anyio
async def test_context_validator_contradicts_triggers_majority_voting():
    """Test that CONTRADICTS verdict triggers 3-pass majority voting."""
    validator = ContextValidatorEngine(model="gpt-4.1-mini", request_delay=0.0)

    call_1 = VeriFactCoTOutput(
        step1_claim_breakdown="c1",
        step2_evidence_extraction="e1",
        step3_entailment_reasoning="r1",
        verdict="CONTRADICTS",
        confidence=0.85,
        evidence_snippet="s1",
    )
    call_2 = VeriFactCoTOutput(
        step1_claim_breakdown="c2",
        step2_evidence_extraction="e2",
        step3_entailment_reasoning="r2",
        verdict="CONTRADICTS",
        confidence=0.90,
        evidence_snippet="s2",
    )
    call_3 = VeriFactCoTOutput(
        step1_claim_breakdown="c3",
        step2_evidence_extraction="e3",
        step3_entailment_reasoning="r3",
        verdict="CONTRADICTS",
        confidence=0.80,
        evidence_snippet="s3",
    )
    call_4 = VeriFactCoTOutput(
        step1_claim_breakdown="c4",
        step2_evidence_extraction="e4",
        step3_entailment_reasoning="r4",
        verdict="NEUTRAL",
        confidence=0.50,
        evidence_snippet="s4",
    )

    with patch.object(validator, "_execute_single_call", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = [call_1, call_2, call_3, call_4]
        result = await validator.verify_claim("premise", "hypothesis", [])

        assert result.verdict == "CONTRADICTS"
        assert mock_call.call_count == 4  # 1 initial + 3 voting passes
        assert "Majority Vote: 3/4" in result.step3_entailment_reasoning


@pytest.mark.anyio
async def test_context_validator_low_confidence_triggers_majority_voting():
    """Test that confidence < 0.7 triggers majority voting."""
    validator = ContextValidatorEngine(model="gpt-4.1-mini", request_delay=0.0)

    call_1 = VeriFactCoTOutput(
        step1_claim_breakdown="c1",
        step2_evidence_extraction="e1",
        step3_entailment_reasoning="r1",
        verdict="SUPPORTS",
        confidence=0.60,
        evidence_snippet="s1",
    )
    call_2 = VeriFactCoTOutput(
        step1_claim_breakdown="c2",
        step2_evidence_extraction="e2",
        step3_entailment_reasoning="r2",
        verdict="SUPPORTS",
        confidence=0.80,
        evidence_snippet="s2",
    )
    call_3 = VeriFactCoTOutput(
        step1_claim_breakdown="c3",
        step2_evidence_extraction="e3",
        step3_entailment_reasoning="r3",
        verdict="SUPPORTS",
        confidence=0.85,
        evidence_snippet="s3",
    )
    call_4 = VeriFactCoTOutput(
        step1_claim_breakdown="c4",
        step2_evidence_extraction="e4",
        step3_entailment_reasoning="r4",
        verdict="NEUTRAL",
        confidence=0.60,
        evidence_snippet="s4",
    )

    with patch.object(validator, "_execute_single_call", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = [call_1, call_2, call_3, call_4]
        result = await validator.verify_claim("premise", "hypothesis", [])

        assert result.verdict == "SUPPORTS"
        assert mock_call.call_count == 4


@pytest.mark.anyio
async def test_exception_crash_behavior():
    """Test that ContextValidatorEngine raises an exception immediately on API error."""
    validator = ContextValidatorEngine(model="gpt-4.1-mini", request_delay=0.0)

    with patch("litellm.acompletion", side_effect=RuntimeError("OpenAI API 500 Error")):
        with pytest.raises(RuntimeError, match="ContextValidatorEngine failed during LLM call"):
            await validator._execute_single_call("test prompt")


@pytest.mark.anyio
async def test_multi_label_sentence_cr_and_cp_rules():
    """
    Test exact user design rules for multi-label citations:
    - If sentence has 3 citations [R1, R2, R3]:
      - R1: SUPPORTS, R2: NEUTRAL, R3: CONTRADICTS
      - Sentence CR score = 1.0 (has_valid_support is True, not averaged)
      - Sentence CP contribution = 1/3 (1 supported / 3 citations)
    """
    sentence = ParsedSentence(
        sentence_id=1,
        text="Dense retrieval outperforms sparse retrieval [R1, R2, R3].",
        clean_text="Dense retrieval outperforms sparse retrieval.",
        citation_labels=["R1", "R2", "R3"],
    )

    papers = [
        Paper(id="p1", title="Paper 1", abstract="Dense is better.", year=2024, source="semantic_scholar"),
        Paper(id="p2", title="Paper 2", abstract="Unrelated study.", year=2023, source="semantic_scholar"),
        Paper(id="p3", title="Paper 3", abstract="Sparse is better.", year=2022, source="arxiv"),
    ]
    references = [
        ReportReference(label="R1", paper_id="p1", title="Paper 1", year=2024, source="semantic_scholar"),
        ReportReference(label="R2", paper_id="p2", title="Paper 2", year=2023, source="semantic_scholar"),
        ReportReference(label="R3", paper_id="p3", title="Paper 3", year=2022, source="arxiv"),
    ]
    report = ResearchReport(
        id="rep-1",
        question="Retrieval trends",
        related_work_markdown="body",
        papers=papers,
        extractions=[],
        synthesis=SynthesisOutput(consensus=[], contradictions=[], open_gaps=[]),
        references=references,
    )

    mock_store = MagicMock()
    mock_store.get_top_k_exemplars = AsyncMock(return_value=[])

    mock_validator = MagicMock()
    mock_validator.verify_claim = AsyncMock(
        side_effect=[
            VeriFactCoTOutput(
                step1_claim_breakdown="c1",
                step2_evidence_extraction="e1",
                step3_entailment_reasoning="r1",
                verdict="SUPPORTS",
                confidence=0.95,
                evidence_snippet="s1",
            ),
            VeriFactCoTOutput(
                step1_claim_breakdown="c2",
                step2_evidence_extraction="e2",
                step3_entailment_reasoning="r2",
                verdict="NEUTRAL",
                confidence=0.90,
                evidence_snippet="s2",
            ),
            VeriFactCoTOutput(
                step1_claim_breakdown="c3",
                step2_evidence_extraction="e3",
                step3_entailment_reasoning="r3",
                verdict="CONTRADICTS",
                confidence=0.85,
                evidence_snippet="s3",
            ),
        ]
    )

    eval_res = await _evaluate_single_sentence(
        sentence=sentence,
        report=report,
        exemplar_store=mock_store,
        validator=mock_validator,
    )

    # Verify user decision:
    assert eval_res.has_valid_support is True  # CR score = 1.0
    assert abs(eval_res.sentence_precision - (1.0 / 3.0)) < 1e-4  # CP contribution = 1/3
    assert len(eval_res.attributions) == 3
    assert eval_res.attributions[0].verdict == "SUPPORTS"
    assert eval_res.attributions[1].verdict == "NEUTRAL"
    assert eval_res.attributions[2].verdict == "CONTRADICTS"


@pytest.mark.anyio
async def test_evaluate_semantic_reliability_aggregate():
    """Test full semantic reliability aggregation across multiple sentences."""
    papers = [
        Paper(id="p1", title="Paper 1", abstract="Abs 1", year=2024, source="semantic_scholar"),
        Paper(id="p2", title="Paper 2", abstract="Abs 2", year=2023, source="semantic_scholar"),
    ]
    references = [
        ReportReference(label="R1", paper_id="p1", title="Paper 1", year=2024, source="semantic_scholar"),
        ReportReference(label="R2", paper_id="p2", title="Paper 2", year=2023, source="semantic_scholar"),
    ]

    markdown = """# Related Work
Recent work shows neural retrieval is effective [R1].
However, traditional BM25 remains competitive in zero-shot setups [R2].

## References
- [R1] Paper 1 (2024)
- [R2] Paper 2 (2023)
"""
    report = ResearchReport(
        id="rep-2",
        question="Dense retrieval",
        related_work_markdown=markdown,
        papers=papers,
        extractions=[],
        synthesis=SynthesisOutput(consensus=[], contradictions=[], open_gaps=[]),
        references=references,
    )

    mock_store = MagicMock()
    mock_store.get_top_k_exemplars = AsyncMock(return_value=[])

    mock_validator = MagicMock()
    # Sentence 1: R1 -> SUPPORTS
    # Sentence 2: R2 -> NEUTRAL
    mock_validator.verify_claim = AsyncMock(
        side_effect=[
            VeriFactCoTOutput(
                step1_claim_breakdown="c1",
                step2_evidence_extraction="e1",
                step3_entailment_reasoning="r1",
                verdict="SUPPORTS",
                confidence=0.95,
                evidence_snippet="s1",
            ),
            VeriFactCoTOutput(
                step1_claim_breakdown="c2",
                step2_evidence_extraction="e2",
                step3_entailment_reasoning="r2",
                verdict="NEUTRAL",
                confidence=0.90,
                evidence_snippet="s2",
            ),
        ]
    )

    scores, sentence_evals = await evaluate_semantic_reliability(
        report=report,
        exemplar_store=mock_store,
        validator_engine=mock_validator,
    )

    assert scores.total_claims_evaluated == 2
    assert scores.supported_claims_count == 1
    assert scores.total_attributions_evaluated == 2
    assert scores.supported_attributions_count == 1
    assert scores.citation_recall == 0.5  # 1/2 sentences supported
    assert scores.citation_precision == 0.5  # 1/2 citations supported
    assert len(sentence_evals) == 2


@pytest.mark.anyio
async def test_evaluate_full_report():
    """Test full report evaluation combining Tier 1 and Tier 2."""
    papers = [Paper(id="p1", title="Paper 1", abstract="Abs 1", year=2024, source="semantic_scholar")]
    references = [ReportReference(label="R1", paper_id="p1", title="Paper 1", year=2024, source="semantic_scholar")]
    markdown = "Finding here [R1].\n\n## References\n- [R1] Paper 1 (2024)"

    report = ResearchReport(
        id="rep-3",
        question="Question",
        related_work_markdown=markdown,
        papers=papers,
        extractions=[],
        synthesis=SynthesisOutput(consensus=[], contradictions=[], open_gaps=[]),
        references=references,
    )

    mock_store = MagicMock()
    mock_store.get_top_k_exemplars = AsyncMock(return_value=[])
    mock_validator = MagicMock()
    mock_validator.model = "gpt-4.1-mini"
    mock_validator.verify_claim = AsyncMock(
        return_value=VeriFactCoTOutput(
            step1_claim_breakdown="c",
            step2_evidence_extraction="e",
            step3_entailment_reasoning="r",
            verdict="SUPPORTS",
            confidence=0.98,
            evidence_snippet="s",
        )
    )

    full_report = await evaluate_full_report(
        report=report,
        exemplar_store=mock_store,
        validator_engine=mock_validator,
    )

    assert full_report.structural_scores.valid_citation_ratio == 1.0
    assert full_report.semantic_scores.citation_precision == 1.0
    assert full_report.semantic_scores.citation_recall == 1.0
    assert full_report.evaluator_model == "gpt-4.1-mini"
