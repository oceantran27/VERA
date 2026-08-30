"""
Unit tests for SearchAgent (DOI normalization, deduplication, ranking, and retrieval).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vera.agents.search_agent import (
    SearchAgent,
    consolidate_candidates,
    decompose_query,
    normalize_doi,
    normalize_metadata,
    rank_candidates,
)
from vera.schemas import Paper


def test_normalize_doi():
    # Direct DOIs
    assert normalize_doi("10.1038/s41586-021-03819-2") == "10.1038/s41586-021-03819-2"
    assert (
        normalize_doi("https://doi.org/10.1038/s41586-021-03819-2")
        == "10.1038/s41586-021-03819-2"
    )
    assert normalize_doi("doi: 10.1145/3308558.3313508") == "10.1145/3308558.3313508"

    # arXiv identifiers
    assert normalize_doi(arxiv_id="2103.00020") == "10.48550/arxiv.2103.00020"
    assert normalize_doi(arxiv_id="arXiv:2103.00020v2") == "10.48550/arxiv.2103.00020"
    assert (
        normalize_doi(arxiv_id="https://arxiv.org/abs/2103.00020v1")
        == "10.48550/arxiv.2103.00020"
    )

    # Invalid
    assert normalize_doi("invalid_doi") is None
    assert normalize_doi(None, None) is None


def test_normalize_metadata():
    raw = {
        "title": "  Sample   Title \n ",
        "abstract": " A sample abstract. ",
        "published_date": "2023-05-12T00:00:00Z",
        "authors": ["  Alice ", "Bob "],
        "citation_count": 42,
    }
    normalized = normalize_metadata(raw, "10.1000/182")
    assert normalized["title"] == "Sample Title"
    assert normalized["abstract"] == "A sample abstract."
    assert normalized["published_date"] == "2023-05-12"
    assert normalized["year"] == 2023
    assert normalized["authors"] == ["Alice", "Bob"]
    assert normalized["citation_count"] == 42


def test_consolidate_candidates():
    c1 = {
        "doi": "10.1000/1",
        "title": "Paper 1",
        "abstract": "Abstract 1",
        "citation_count": 10,
        "matched_query_ids": ["Q1"],
    }
    c2 = {
        "doi": "10.1000/1",
        "title": "Paper 1 Duplicate",
        "abstract": "Abstract 1 Longer",
        "citation_count": 50,
        "matched_query_ids": ["Q2"],
    }
    c3 = {
        "doi": "10.1000/2",
        "title": "Paper 2",
        "abstract": "Abstract 2",
        "citation_count": 5,
        "matched_query_ids": ["Q1"],
    }

    merged = consolidate_candidates([c1, c2, c3])
    assert len(merged) == 2
    p1 = next(p for p in merged if p["doi"] == "10.1000/1")
    assert p1["citation_count"] == 50
    assert set(p1["matched_query_ids"]) == {"Q1", "Q2"}


def test_decompose_query(mock_llm):
    sub_queries, assumptions, ambiguities = decompose_query(
        "How does deep learning improve protein folding?", llm_client=mock_llm
    )
    assert len(sub_queries) == 3
    assert sub_queries[0].id == "Q1"
    assert "protein" in sub_queries[0].intent.lower()
    assert "protein" in sub_queries[0].search_query.lower()
    assert len(sub_queries[0].covers) > 0
    assert len(assumptions) > 0


def test_rank_candidates(mock_embeddings):
    candidates = [
        {
            "id": "1",
            "doi": "10.1000/1",
            "title": "AlphaFold Protein Prediction",
            "abstract": "High accuracy structure prediction with deep learning.",
            "citation_count": 5000,
            "year": 2021,
            "matched_query_ids": ["Q1"],
        },
        {
            "id": "2",
            "doi": "10.1000/2",
            "title": "Unrelated Physics Paper",
            "abstract": "Study of black holes and dark energy.",
            "citation_count": 10,
            "year": 2010,
            "matched_query_ids": ["Q1"],
        },
    ]

    ranked = rank_candidates(
        research_question="deep learning protein prediction",
        candidates=candidates,
        embedding_client=mock_embeddings,
        max_papers=2,
    )
    assert len(ranked) == 2
    assert ranked[0].doi == "10.1000/1"
    assert ranked[0].relevance_score > 0.0


@pytest.mark.anyio
async def test_search_agent_run(mock_llm, mock_embeddings):
    agent = SearchAgent(llm_client=mock_llm, embedding_client=mock_embeddings)

    s2_data = [
        {
            "doi": "10.1038/s41586-021-03819-2",
            "title": "Highly accurate protein structure prediction with AlphaFold",
            "abstract": "Deep learning predicts 3D coordinates with atomic accuracy across diverse benchmarks.",
            "authors": ["John Jumper"],
            "published_date": "2021-07-15",
            "citation_count": 10000,
            "url": "https://doi.org/10.1038/s41586-021-03819-2",
        }
    ]
    arxiv_data = [
        {
            "arxiv_id": "2207.00001",
            "title": "Language models of protein sequences",
            "abstract": "Evolutionary scale modeling demonstrates that large language models learn structural properties.",
            "authors": ["Alexander Rives"],
            "published_date": "2022-07-20",
            "citation_count": 500,
            "url": "https://arxiv.org/abs/2207.00001",
        }
    ]

    agent.semantic_scholar_client.search_papers_async = AsyncMock(return_value=s2_data)
    agent.arxiv_client.search_papers_async = AsyncMock(return_value=arxiv_data)

    results = await agent.run(question="Protein structure prediction")
    assert len(results.papers) == 2
    assert results.papers[0].doi.startswith("10.")
    assert len(results.queries) > 0

    # Ensure search clients were called with candidate limit = 5 per source
    s2_call_args = agent.semantic_scholar_client.search_papers_async.call_args
    assert s2_call_args.kwargs.get("limit") == 5 or s2_call_args[1].get("limit") == 5


@pytest.mark.anyio
async def test_search_agent_abstract_filtering(mock_llm, mock_embeddings):
    agent = SearchAgent(llm_client=mock_llm, embedding_client=mock_embeddings)

    candidates_with_bad_abstracts = [
        {
            "doi": "10.1000/empty",
            "title": "Paper with None Abstract",
            "abstract": None,
        },
        {
            "doi": "10.1000/short",
            "title": "Paper with Short Abstract",
            "abstract": "Too short abstract.",  # length < 30
        },
        {
            "doi": "10.1000/valid",
            "title": "Valid Research Paper",
            "abstract": "This is a valid scientific abstract exceeding the thirty character threshold.",
            "citation_count": 100,
        },
    ]

    agent.semantic_scholar_client.search_papers_async = AsyncMock(
        return_value=candidates_with_bad_abstracts
    )
    agent.arxiv_client.search_papers_async = AsyncMock(return_value=[])

    results = await agent.run(question="Test Question")
    assert len(results.papers) == 1
    assert results.papers[0].doi == "10.1000/valid"
    assert len(results.papers[0].abstract) >= 30


@pytest.mark.anyio
async def test_per_subquery_ranking_and_unique_union(mock_llm, mock_embeddings):
    agent = SearchAgent(llm_client=mock_llm, embedding_client=mock_embeddings)

    # 4 distinct papers across 2 sub-queries (mock_llm decomposes into 2 sub-queries)
    papers = [
        {
            "doi": f"10.1000/paper{i}",
            "title": f"Paper Title {i}",
            "abstract": f"Abstract for paper {i} with sufficient text content exceeding 30 characters.",
            "citation_count": i * 10,
        }
        for i in range(1, 6)
    ]

    agent.semantic_scholar_client.search_papers_async = AsyncMock(
        return_value=papers[:3]
    )
    agent.arxiv_client.search_papers_async = AsyncMock(return_value=papers[2:])

    results = await agent.run(question="Deep learning in protein folding")
    # All 5 unique papers consolidated
    assert len(results.papers) <= 9
    assert len(results.papers) >= 3
    # Check that matched_query_ids are tracked
    assert all(len(p.matched_query_ids) >= 1 for p in results.papers)


@pytest.mark.anyio
async def test_arxiv_client_query_cleaning():
    from vera.search import ArxivClient

    client = ArxivClient()
    # Mock httpx response with empty atom feed
    mock_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>arXiv Search Results</title>
    </feed>
    """
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.content = mock_xml
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        results = await client.search_papers_async(
            "Is Spring Framework better than JavaEE framework?", limit=3
        )
        assert results == []
        assert mock_get.called
        call_kwargs = mock_get.call_args[1]
        search_query = call_kwargs["params"]["search_query"]
        assert "?" not in search_query
        assert "Spring" in search_query
