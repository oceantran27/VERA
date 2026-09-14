from __future__ import annotations

import json
from types import SimpleNamespace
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
from app.services.pipeline import (
    ClaimSegmentationItem,
    EntityTaggingItem,
    ExtractionAgent,
    ResearchPipeline,
    _attach_entities_to_claims,
)


def test_attach_entities_to_claims_matches_by_recomputed_span_overlap() -> None:
    abstract = "We propose BERT for text classification. BERT is evaluated on GLUE."
    claim_items = [
        ClaimSegmentationItem(text="We propose BERT for text classification.", rhetorical_type=RhetoricalType.OWN_METHOD),
        ClaimSegmentationItem(text="BERT is evaluated on GLUE.", rhetorical_type=RhetoricalType.OWN_FINDING),
    ]
    entity_items = [
        EntityTaggingItem(text="BERT", entity_type="Method", start=11, end=15),
        EntityTaggingItem(text="GLUE", entity_type="Dataset", start=65, end=69),
    ]

    claims = _attach_entities_to_claims(
        paper_id="p1", abstract=abstract, claim_items=claim_items, entity_items=entity_items
    )

    assert len(claims) == 2
    assert [entity.text for entity in claims[0].entities] == ["BERT"]
    assert [entity.text for entity in claims[1].entities] == ["GLUE"]


def test_attach_entities_to_claims_handles_repeated_entity_text() -> None:
    # "BERT" appears in both claims; the recomputed span should route each mention to
    # the claim whose (LLM-reported) span it actually falls inside.
    abstract = "BERT improves accuracy. Later work extends BERT with more data."
    claim_items = [
        ClaimSegmentationItem(text="BERT improves accuracy.", rhetorical_type=RhetoricalType.OWN_FINDING),
        ClaimSegmentationItem(text="Later work extends BERT with more data.", rhetorical_type=RhetoricalType.COMPARISON_TO_PRIOR_WORK),
    ]
    first_bert_start = abstract.index("BERT")
    second_bert_start = abstract.index("BERT", first_bert_start + 1)
    entity_items = [
        EntityTaggingItem(text="BERT", entity_type="Method", start=first_bert_start, end=first_bert_start + 4),
        EntityTaggingItem(text="BERT", entity_type="Method", start=second_bert_start, end=second_bert_start + 4),
    ]

    claims = _attach_entities_to_claims(
        paper_id="p1", abstract=abstract, claim_items=claim_items, entity_items=entity_items
    )

    assert len(claims[0].entities) == 1
    assert len(claims[1].entities) == 1


def test_extraction_agent_forward_combines_two_llm_calls() -> None:
    agent = ExtractionAgent()
    abstract = "We propose BERT for text classification."
    paper = Paper(id="p1", title="T", abstract=abstract, source="arxiv")

    agent.entity_tagger = MagicMock(
        return_value=SimpleNamespace(
            entities_json=json.dumps({"entities": [{"text": "BERT", "entity_type": "Method", "start": 11, "end": 15}]})
        )
    )
    agent.claim_segmenter = MagicMock(
        return_value=SimpleNamespace(
            claims_json=json.dumps(
                {"claims": [{"text": abstract, "rhetorical_type": "OWN_METHOD"}]}
            )
        )
    )

    claims = agent.forward(question="irrelevant", paper=paper)

    assert len(claims) == 1
    assert claims[0].paper_id == "p1"
    assert claims[0].rhetorical_type == RhetoricalType.OWN_METHOD
    assert [entity.text for entity in claims[0].entities] == ["BERT"]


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
            raise ValueError("Model output did not contain JSON: garbage")
        return [Claim(paper_id=paper.id, text=f"claim from {paper.id}", rhetorical_type=RhetoricalType.OWN_FINDING)]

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
