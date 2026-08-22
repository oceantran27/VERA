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
)
from vera.schemas import DiscoveryRunStatus


def test_doi_normalizer():
    normalizer = DoiNormalizer()
    assert normalizer.normalize(raw_doi="10.1038/s41586-021-03819-2") == "10.1038/s41586-021-03819-2"
    assert normalizer.normalize(raw_doi="https://doi.org/10.1101/2022.07.20.500902") == "10.1101/2022.07.20.500902"
    assert normalizer.normalize(arxiv_id="2103.12345v1") == "10.48550/arxiv.2103.12345"
    assert normalizer.normalize(raw_doi="invalid_string") is None


def test_metadata_normalizer():
    normalizer = MetadataNormalizer()
    candidate = {
        "title": "  Deep Learning   for Genomics  ",
        "abstract": " An abstract   summary. ",
        "authors": ["Alice Smith", " Bob Jones "],
        "published_date": "2023-05-12T00:00:00Z",
        "citation_count": 42,
    }
    cleaned = normalizer.normalize(candidate, canonical_doi="10.1000/182")
    assert cleaned["doi"] == "10.1000/182"
    assert cleaned["title"] == "Deep Learning for Genomics"
    assert cleaned["abstract"] == "An abstract summary."
    assert cleaned["published_date"] == "2023-05-12"
    assert cleaned["citation_count"] == 42


def test_candidate_consolidator():
    consolidator = CandidateConsolidator()
    candidates = [
        {"doi": "10.1000/1", "title": "Paper 1", "citation_count": 10, "matched_query_ids": ["Q1"]},
        {"doi": "10.1000/1", "title": "Paper 1", "citation_count": 25, "matched_query_ids": ["Q2"]},
        {"doi": "10.1000/2", "title": "Paper 2", "citation_count": 5, "matched_query_ids": ["Q1"]},
    ]
    result = consolidator.consolidate(candidates)
    assert len(result) == 2
    p1 = next(p for p in result if p["doi"] == "10.1000/1")
    assert p1["citation_count"] == 25
    assert set(p1["matched_query_ids"]) == {"Q1", "Q2"}


def test_relevance_ranker(mock_embeddings):
    ranker = RelevanceRanker(embedding_client=mock_embeddings)
    candidates = [
        {"doi": "10.1/a", "title": "AlphaFold", "abstract": "Protein structure", "citation_count": 1000, "published_date": "2023-01-01"},
        {"doi": "10.1/b", "title": "Random Paper", "abstract": "Cooking recipes", "citation_count": 0, "published_date": "2010-01-01"},
    ]
    ranked = ranker.rank("Protein structure prediction", candidates, max_papers=2)
    assert len(ranked) == 2
    assert ranked[0]["doi"] == "10.1/a"


def test_query_decomposer(mock_llm):
    decomposer = QueryDecomposer(llm_client=mock_llm)
    queries = decomposer.decompose("How does deep learning predict protein structures?")
    assert len(queries) <= 3
    assert len(queries) >= 1


def test_discovery_service(mock_llm, mock_embeddings):
    service = DiscoveryService(llm_client=mock_llm, embedding_client=mock_embeddings)
    response = asyncio.run(service.run("Deep learning protein folding", max_papers=2))
    assert response.status in [DiscoveryRunStatus.COMPLETED, DiscoveryRunStatus.COMPLETED_WITH_WARNINGS]
    assert response.discovery_run_id.startswith("DR-")
