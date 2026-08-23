"""
Unit tests for Layer 1 Discovery module.
"""

import asyncio

from vera.discovery import (
    CandidateConsolidator,
    DiscoveryService,
    DoiNormalizer,
    MetadataNormalizer,
    QueryDecomposer,
    RelevanceRanker,
    consolidate_candidates,
    decompose_query,
    normalize_doi,
    normalize_metadata,
    rank_candidates,
)
from vera.schemas import DiscoveryRunStatus


def test_normalize_doi():
    # Direct function testing
    assert (
        normalize_doi(raw_doi="10.1038/s41586-021-03819-2")
        == "10.1038/s41586-021-03819-2"
    )
    assert (
        normalize_doi(raw_doi="https://doi.org/10.1101/2022.07.20.500902")
        == "10.1101/2022.07.20.500902"
    )
    assert normalize_doi(arxiv_id="2103.12345v1") == "10.48550/arxiv.2103.12345"
    assert normalize_doi(raw_doi="invalid_string") is None

    # Shim class testing
    normalizer = DoiNormalizer()
    assert (
        normalizer.normalize(raw_doi="10.1038/s41586-021-03819-2")
        == "10.1038/s41586-021-03819-2"
    )


def test_normalize_metadata():
    candidate = {
        "title": "  Deep Learning   for Genomics  ",
        "abstract": " An abstract   summary. ",
        "authors": ["Alice Smith", " Bob Jones "],
        "published_date": "2023-05-12T00:00:00Z",
        "citation_count": 42,
    }
    # Direct function
    cleaned = normalize_metadata(candidate, canonical_doi="10.1000/182")
    assert cleaned["doi"] == "10.1000/182"
    assert cleaned["title"] == "Deep Learning for Genomics"
    assert cleaned["abstract"] == "An abstract summary."
    assert cleaned["published_date"] == "2023-05-12"
    assert cleaned["citation_count"] == 42

    # Shim class
    normalizer = MetadataNormalizer()
    cleaned_shim = normalizer.normalize(candidate, canonical_doi="10.1000/182")
    assert cleaned_shim["doi"] == "10.1000/182"


def test_consolidate_candidates():
    candidates = [
        {
            "doi": "10.1000/1",
            "title": "Paper 1",
            "citation_count": 10,
            "matched_query_ids": ["Q1"],
        },
        {
            "doi": "10.1000/1",
            "title": "Paper 1",
            "citation_count": 25,
            "matched_query_ids": ["Q2"],
        },
        {
            "doi": "10.1000/2",
            "title": "Paper 2",
            "citation_count": 5,
            "matched_query_ids": ["Q1"],
        },
    ]
    # Direct function
    result = consolidate_candidates(candidates)
    assert len(result) == 2
    p1 = next(p for p in result if p["doi"] == "10.1000/1")
    assert p1["citation_count"] == 25
    assert set(p1["matched_query_ids"]) == {"Q1", "Q2"}

    # Shim class
    consolidator = CandidateConsolidator()
    result_shim = consolidator.consolidate(candidates)
    assert len(result_shim) == 2


def test_rank_candidates(mock_embeddings):
    candidates = [
        {
            "doi": "10.1/a",
            "title": "AlphaFold",
            "abstract": "Protein structure",
            "citation_count": 1000,
            "published_date": "2023-01-01",
        },
        {
            "doi": "10.1/b",
            "title": "Random Paper",
            "abstract": "Cooking recipes",
            "citation_count": 0,
            "published_date": "2010-01-01",
        },
    ]
    # Direct function
    ranked = rank_candidates(
        "Protein structure prediction",
        candidates,
        embedding_client=mock_embeddings,
        max_papers=2,
    )
    assert len(ranked) == 2
    assert ranked[0]["doi"] == "10.1/a"

    # Shim class
    ranker = RelevanceRanker(embedding_client=mock_embeddings)
    ranked_shim = ranker.rank("Protein structure prediction", candidates, max_papers=2)
    assert len(ranked_shim) == 2
    assert ranked_shim[0]["doi"] == "10.1/a"


def test_decompose_query(mock_llm):
    # Direct function
    queries = decompose_query(
        "How does deep learning predict protein structures?", llm_client=mock_llm
    )
    assert len(queries) <= 3
    assert len(queries) >= 1

    # Shim class
    decomposer = QueryDecomposer(llm_client=mock_llm)
    queries_shim = decomposer.decompose(
        "How does deep learning predict protein structures?"
    )
    assert len(queries_shim) <= 3


def test_discovery_service(mock_llm, mock_embeddings):
    service = DiscoveryService(llm_client=mock_llm, embedding_client=mock_embeddings)
    response = asyncio.run(service.run("Deep learning protein folding", max_papers=2))
    assert response.status in [
        DiscoveryRunStatus.COMPLETED,
        DiscoveryRunStatus.COMPLETED_WITH_WARNINGS,
    ]
    assert response.discovery_run_id.startswith("DR-")
