from __future__ import annotations

import asyncio
from typing import Optional
from uuid import uuid4

import pytest

from app.config import get_settings
from app.models import (
    Paper,
    ResearchReport,
    SentenceUnit,
    StatusEvent,
)
from app.services.edge_plan import edge_planner
from app.services.group_plan import assign_sections, build_unit_cards
from app.services.pipeline import (
    ResearchPipeline,
    assemble_sectioned_draft,
    write_group_plan_draft,
)
from app.store import InMemoryReportStore


def _sample_papers() -> list[Paper]:
    return [
        Paper(
            id="p1",
            title="Paper One Title",
            abstract="Sentence one about methodology. Sentence two about results.",
            source="semantic_scholar",
            url="https://example.com/p1",
            year=2021,
            authors=["Alice"],
            doi="10.1000/1",
        ),
        Paper(
            id="p2",
            title="Paper Two Title",
            abstract="Sentence three with related problem. Sentence four comparing outcomes.",
            source="arxiv",
            url="https://example.com/p2",
            year=2022,
            authors=["Bob"],
            doi="10.1000/2",
        ),
    ]


def _sample_units(papers: list[Paper]) -> list[SentenceUnit]:
    units = []
    for paper in papers:
        for idx, text in enumerate(paper.abstract.split(". "), start=1):
            if text.strip():
                clean_text = text.strip().rstrip(".") + "."
                units.append(
                    SentenceUnit(
                        unit_id=f"{paper.id}.u{idx}",
                        paper_id=paper.id,
                        sentence_id=idx,
                        parent_start=0,
                        parent_end=len(clean_text),
                        text=clean_text,
                    )
                )
    return units


def test_edge_planner_with_none_outline():
    """Verify that edge_planner does not raise AttributeError when outline is None."""
    papers = _sample_papers()
    settings = get_settings()
    log = []
    planner = edge_planner(papers, outline=None, settings=settings, log=log)
    assert callable(planner)
    cards, _, _ = build_unit_cards(papers, _sample_units(papers), outline=None)
    draft = planner("What are the methods?", cards)
    assert draft.groups == []
    assert len(log) == 1
    assert "Outline unavailable" in log[0]["warnings"][0]


def test_assign_sections_and_assemble_draft_with_none_outline():
    """Verify assign_sections and assemble_sectioned_draft handle outline=None gracefully."""
    papers = _sample_papers()
    units = _sample_units(papers)
    cards, int_map, paper_of_number = build_unit_cards(papers, units, outline=None)
    paper_rank = {paper.id: idx for idx, paper in enumerate(papers)}

    # Call write_group_plan_draft with a mock writer and outline=None
    def mock_writer(prompt: str) -> str:
        # returns valid JSON conforming to WriterOutputSchema where sections match item_ids (S1, S2)
        return (
            '{"sections": ['
            '{"name": "S1", "sentences": [{"text": "Paper One studies methods [R1].", "unit_ids": ["1"]}]},'
            '{"name": "S2", "sentences": [{"text": "Paper Two compares outcomes [R2].", "unit_ids": ["3"]}]}'
            ']}'
        )

    settings = get_settings()
    draft = write_group_plan_draft(
        question="How do methods compare?",
        outline=None,
        papers=papers,
        units=units,
        settings=settings,
        writer=mock_writer,
    )
    assert draft is not None
    assert "General context" in draft.markdown
    assert "[R1]" in draft.markdown
    assert "[R2]" in draft.markdown
    assert len(draft.sentences) == 2


@pytest.mark.anyio
async def test_pipeline_recovers_gracefully_when_outline_builder_fails():
    """Verify pipeline catches outline builder exception and completes using fallback."""
    papers = _sample_papers()
    units = _sample_units(papers)
    settings = get_settings()

    async def failing_outline_builder(question, p, u, s):
        raise RuntimeError("Simulated community detection failure in Louvain")

    class MockSearchAgent:
        async def run(self, question, limit):
            from app.models import SearchResults
            return SearchResults(papers=papers, warnings=[])

    class MockArtifactStore:
        async def store_papers(self, report_id, p):
            pass

        async def store_report(self, report):
            pass

    def mock_writer(prompt: str) -> str:
        return (
            '{"sections": ['
            '{"name": "S1", "sentences": [{"text": "Overview of paper one [R1].", "unit_ids": ["1"]}]},'
            '{"name": "S2", "sentences": [{"text": "Overview of paper two [R2].", "unit_ids": ["3"]}]}'
            ']}'
        )

    def group_plan_writer(*args, **kwargs):
        arg_list = list(args)
        if len(arg_list) > 8:
            arg_list[8] = mock_writer
        else:
            kwargs["writer"] = mock_writer
        return write_group_plan_draft(*arg_list, **kwargs)

    in_memory_store = InMemoryReportStore()

    pipeline = ResearchPipeline(
        settings=settings,
        search_agent=MockSearchAgent(),
        artifact_store=MockArtifactStore(),
        outline_builder=failing_outline_builder,
        group_plan_writer=group_plan_writer,
        report_store=in_memory_store,
    )

    events: list[StatusEvent] = []

    async def on_status(event: StatusEvent):
        events.append(event)

    report_id = str(uuid4())
    report = await pipeline.run(
        report_id=report_id,
        question="Test Question",
        status=on_status,
        console_log=False,
    )

    assert report is not None
    assert report.outline is None
    # Verify outline warning was registered
    assert any("OutlineAgent failed" in w for w in report.warnings)
    # Verify pipeline finished successfully
    assert any(e.event == "done" for e in events)


@pytest.mark.anyio
async def test_persistence_precedes_done_event():
    """Verify that report is already in report_store at the exact moment event='done' is emitted."""
    papers = _sample_papers()
    settings = get_settings()

    class MockSearchAgent:
        async def run(self, question, limit):
            from app.models import SearchResults
            return SearchResults(papers=papers, warnings=[])

    class MockArtifactStore:
        async def store_papers(self, report_id, p):
            pass

        async def store_report(self, report):
            pass

    def mock_writer(prompt: str) -> str:
        return (
            '{"sections": ['
            '{"name": "S1", "sentences": [{"text": "Summary [R1].", "unit_ids": ["1"]}]}'
            ']}'
        )

    def group_plan_writer(*args, **kwargs):
        arg_list = list(args)
        if len(arg_list) > 8:
            arg_list[8] = mock_writer
        else:
            kwargs["writer"] = mock_writer
        return write_group_plan_draft(*arg_list, **kwargs)

    in_memory_store = InMemoryReportStore()

    pipeline = ResearchPipeline(
        settings=settings,
        search_agent=MockSearchAgent(),
        artifact_store=MockArtifactStore(),
        outline_builder=lambda q, p, u, s: None,
        group_plan_writer=group_plan_writer,
        report_store=in_memory_store,
    )

    persisted_at_done: Optional[ResearchReport] = None

    async def on_status(event: StatusEvent):
        nonlocal persisted_at_done
        if event.event == "done":
            # Check store at the exact instant the done event arrives
            persisted_at_done = in_memory_store.get(event.report_id)

    report_id = str(uuid4())
    await pipeline.run(
        report_id=report_id,
        question="Test Persistence Timing",
        status=on_status,
        console_log=False,
    )

    assert persisted_at_done is not None
    assert persisted_at_done.id == report_id
