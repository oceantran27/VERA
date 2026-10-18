from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
import pytest

from app.config import Settings
from app.models import (
    Claim,
    CitationVerificationReport,
    ConsistencyReport,
    Paper,
    RelatedWorkDraft,
    RhetoricalType,
    SearchResults,
    SynthesisOutput,
)
from app.services.pipeline import ExtractionAgent, ResearchPipeline
from app.services.scierc_service import RawEntitySpan


def test_extraction_agent_forward_with_injected_services() -> None:
    abstract = "We propose BERT for text classification. BERT is evaluated on GLUE benchmark."
    paper = Paper(id="p1", title="BERT Paper", abstract=abstract, source="arxiv")

    mock_scibert = MagicMock()
    mock_scibert.predict_roles.return_value = ["METHOD", "RESULT"]

    mock_scierc = MagicMock()
    mock_scierc.extract_entities_in_sentences.return_value = [
        RawEntitySpan(text="BERT", label="Method", start=11, end=15, confidence=0.99),
        RawEntitySpan(text="BERT", label="Method", start=41, end=45, confidence=0.99),
        RawEntitySpan(text="GLUE benchmark", label="Material", start=62, end=76, confidence=0.95),
    ]

    agent = ExtractionAgent(scibert_service=mock_scibert, scierc_service=mock_scierc)
    claims = agent.forward(question="irrelevant", paper=paper)

    assert len(claims) == 2
    assert claims[0].paper_id == "p1"
    assert claims[0].text == "We propose BERT for text classification."
    assert claims[0].rhetorical_type == RhetoricalType.METHOD
    assert len(claims[0].entities) == 1
    assert claims[0].entities[0].text == "BERT"
    assert claims[0].entities[0].entity_type == "Method"

    assert claims[1].paper_id == "p1"
    assert claims[1].text == "BERT is evaluated on GLUE benchmark."
    assert claims[1].rhetorical_type == RhetoricalType.RESULT
    assert len(claims[1].entities) == 2
    assert claims[1].entities[0].text == "BERT"
    assert claims[1].entities[1].text == "GLUE benchmark"
    assert claims[1].entities[1].entity_type == "Material"


def test_extraction_agent_forward_empty_abstract() -> None:
    agent = ExtractionAgent(scibert_service=MagicMock(), scierc_service=MagicMock())
    paper = Paper(id="p1", title="Empty", abstract="", source="arxiv")
    assert agent.forward("q", paper) == []


@pytest.mark.anyio
async def test_pipeline_isolates_extraction_failures_per_paper() -> None:
    papers = [
        Paper(id="p1", title="Paper 1", abstract="Abstract 1", source="arxiv"),
        Paper(id="p2", title="Paper 2", abstract="Abstract 2", source="arxiv"),
        Paper(id="p3", title="Paper 3", abstract="Abstract 3", source="arxiv"),
    ]

    class FakeSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            return SearchResults(papers=papers, warnings=[])

    class FakeArtifactStore:
        async def store_papers(self, *args, **kwargs) -> None:
            pass

        async def store_report(self, *args, **kwargs) -> None:
            pass

    def fake_extraction(question: str, paper: Paper) -> list[Claim]:
        if paper.id == "p2":
            raise ValueError("Encoder inference error")
        return [Claim(paper_id=paper.id, text=f"claim from {paper.id}", rhetorical_type=RhetoricalType.RESULT)]

    class FakeEdgeAgent:
        async def run(self, claims: list[Claim]):
            return [], ConsistencyReport(is_consistent=True)

    class FakeCitationVerificationAgent:
        async def run(self, markdown: str, claims: list[Claim], label_to_paper_id: dict[str, str]):
            return CitationVerificationReport()

    pipeline = ResearchPipeline(
        settings=Settings(llm_api_key="test-key"),
        search_agent=FakeSearchAgent(),
        extraction_agent=MagicMock(side_effect=fake_extraction),
        concept_agent=AsyncMock(side_effect=lambda papers, claims: (claims, [])),
        edge_agent=FakeEdgeAgent(),
        synthesis_agent=MagicMock(return_value=SynthesisOutput()),
        writer_agent=MagicMock(return_value=RelatedWorkDraft(markdown="## Related Work")),
        citation_verification_agent=FakeCitationVerificationAgent(),
        artifact_store=FakeArtifactStore(),
    )

    events = []

    async def status(event) -> None:
        events.append(event)

    report = await pipeline.run("report-1", "test question", status)

    assert [claim.paper_id for claim in report.extractions] == ["p1", "p3"]
    assert any("p2" in warning for warning in report.warnings)
