"""
Integration tests for VERA multi-agent pipeline.
"""

from unittest.mock import AsyncMock, MagicMock

import dspy
import pytest

from vera.agents import (
    ExtractionAgent,
    SearchAgent,
    SynthesisAgent,
    VerificationAgent,
    WriterAgent,
)
from vera.pipeline import PipelineService
from vera.schemas import (
    RelatedWorkDraft,
    SearchResults,
    StatusEvent,
    SynthesisOutput,
    ThematicCluster,
)


@pytest.mark.anyio
async def test_pipeline_service_e2e(sample_papers, mock_embeddings, tmp_path):
    # Mock agents
    search_agent = SearchAgent()
    search_agent.run = AsyncMock(
        return_value=SearchResults(
            papers=sample_papers[:2], queries=["deep learning genomics"]
        )
    )

    extraction_agent = ExtractionAgent()
    extraction_agent.predictor = MagicMock(
        return_value=dspy.Prediction(
            extraction_json='{"claims": ["Foundational finding"], "methods": ["Deep Learning"], "datasets": ["CASP"], "results": ["90%"], "limitations": ["Compute"]}'
        )
    )

    synthesis_agent = SynthesisAgent(embedding_client=mock_embeddings)
    synthesis_agent.predictor = MagicMock(
        return_value=dspy.Prediction(
            synthesis_json='{"consensus": ["Consensus finding"], "contradictions": [], "open_gaps": ["Open challenge"]}'
        )
    )

    writer_agent = WriterAgent()
    writer_agent.predictor = MagicMock(
        return_value=dspy.Prediction(
            markdown="# Related Work\n\nSynthesized review with citations [R1] and [R2].\n\n## References\n- [R1] Paper 1\n- [R2] Paper 2"
        )
    )

    verification_agent = VerificationAgent(embedding_client=mock_embeddings)
    verification_agent.decontextualizer = MagicMock(
        return_value=dspy.Prediction(claims_json='{"claims": ["Claim 1"]}')
    )
    verification_agent.entailment_judge = MagicMock(
        return_value=dspy.Prediction(
            verdict_json='{"label": "SUPPORTED", "confidence": 0.95, "primary_evidence": "Snippets", "explanation": "Confirmed."}'
        )
    )

    pipeline = PipelineService(
        search_agent=search_agent,
        extraction_agent=extraction_agent,
        synthesis_agent=synthesis_agent,
        writer_agent=writer_agent,
        verification_agent=verification_agent,
    )

    events = []

    async def status_recorder(event: StatusEvent):
        events.append(event)

    out_file = tmp_path / "report.json"
    result = await pipeline.run(
        query="Impact of deep learning on genomics",
        max_papers=2,
        output_path=str(out_file),
        status=status_recorder,
    )

    assert result.status == "COMPLETED"
    assert result.id.startswith("REP-")
    assert len(result.papers) == 2
    assert len(result.extractions) == 2
    assert len(result.synthesis.consensus) == 1
    assert "[R1]" in result.related_work_markdown
    assert len(result.references) == 2
    assert result.verification is not None
    assert result.verification.faithfulness_score == 100.0

    # Verify event stream
    event_types = [e.event for e in events]
    assert "queued" in event_types
    assert "agent_started" in event_types
    assert "agent_progress" in event_types
    assert "agent_completed" in event_types
    assert "done" in event_types

    assert out_file.exists()
    md_file = tmp_path / "report.md"
    assert md_file.exists()
    md_text = md_file.read_text(encoding="utf-8")
    assert "## 4. Scientific Claim Verification & Audit View" in md_text
    assert "Faithfulness Score" in md_text
