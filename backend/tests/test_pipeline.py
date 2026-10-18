from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.models import Paper
from app.services.search import SearchAgent


def test_dedupe_prefers_unique_title_or_doi() -> None:
    papers = [
        Paper(id="1", title="Paper A", abstract="A", source="semantic_scholar", doi="10.1000/xyz"),
        Paper(id="2", title="Paper A Duplicate", abstract="A2", source="arxiv", doi="10.1000/xyz"),
        Paper(id="3", title="Paper B", abstract="B", source="arxiv"),
        Paper(id="4", title="Paper B", abstract="B2", source="semantic_scholar"),
    ]

    deduped = SearchAgent._dedupe_and_limit(papers, limit=10)

    assert [paper.id for paper in deduped] == ["1", "3"]


@pytest.mark.anyio
async def test_search_agent_returns_partial_results_when_one_source_fails() -> None:
    agent = SearchAgent()
    semantic_papers = [
        Paper(id="1", title="Paper A", abstract="A", source="semantic_scholar"),
        Paper(id="2", title="Paper B", abstract="B", source="semantic_scholar"),
    ]

    agent._search_semantic_scholar = AsyncMock(return_value=semantic_papers)
    agent._search_arxiv = AsyncMock(side_effect=RuntimeError("rate limited"))

    results = await agent.run("test question", limit=10)

    assert [paper.id for paper in results.papers] == ["1", "2"]
    assert results.warnings == ["arXiv search failed: rate limited"]


ALEXNET_Q = "How have convolutional neural network architectures for image classification evolved from AlexNet to ResNet and Vision Transformers?"
BEAM_Q = "How do beam search, top-k, and nucleus sampling affect the quality and diversity of neural text generation?"


def test_clean_query_keeps_named_entities_past_eight_words() -> None:
    cleaned = SearchAgent._clean_query(ALEXNET_Q)

    for name in ("AlexNet", "ResNet", "Vision Transformers"):
        assert name in cleaned
    assert "have" not in cleaned.split()


def test_clean_query_keeps_hyphenated_terms_and_tail_words() -> None:
    cleaned = SearchAgent._clean_query(BEAM_Q)

    assert "top k" in cleaned
    assert "generation" in cleaned
    assert cleaned.split().count("sampling") == 1


def test_clean_query_falls_back_to_question_when_no_terms() -> None:
    assert SearchAgent._clean_query("what is the") == "what is the"


def test_arxiv_query_quotes_compounds_and_filters_to_cs() -> None:
    strict = SearchAgent._arxiv_query(BEAM_Q, strict=True)
    loose = SearchAgent._arxiv_query(BEAM_Q, strict=False)

    assert 'all:"top k"' in strict and strict.endswith("AND cat:cs.*")
    assert " OR " in loose and "all:generation" in loose
    assert "cat:" not in SearchAgent._arxiv_query(BEAM_Q, strict=True, restrict_to_cs=False)


@pytest.mark.anyio
async def test_semantic_scholar_sends_field_filter_and_falls_back_without_it() -> None:
    calls: list[dict] = []

    class FakeResponse:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"data": self._data}

    class FakeClient:
        async def get(self, url, params=None, headers=None):
            calls.append(params)
            if "fieldsOfStudy" in params:
                return FakeResponse([])
            return FakeResponse([{"paperId": "p1", "title": "T", "abstract": "A"}])

    papers = await SearchAgent()._search_semantic_scholar(FakeClient(), BEAM_Q, 10)

    assert [p.id for p in papers] == ["p1"]
    assert calls[0]["fieldsOfStudy"] == "Computer Science"
    assert "fieldsOfStudy" not in calls[-1]
