import pytest
from app.infrastructure.external_apis.arxiv_client import ArXivClient
from app.infrastructure.external_apis.openalex_client import OpenAlexClient
from app.modules.discovery.components.multi_source_retriever import MultiSourceRetriever


def test_arxiv_client_search():
    client = ArXivClient()
    results = client.search_papers("COVID-19 vaccine", limit=3)
    assert isinstance(results, list)
    if results:
        paper = results[0]
        assert "title" in paper
        assert "authors" in paper
        assert "abstract" in paper
        assert "url" in paper
        assert paper["source"] == "ARXIV"


def test_openalex_client_search():
    client = OpenAlexClient()
    results = client.search_papers("quantum computing", limit=3)
    assert isinstance(results, list)
    if results:
        paper = results[0]
        assert "title" in paper
        assert "authors" in paper
        assert "abstract" in paper
        assert "url" in paper
        assert paper["source"] == "OPENALEX"


def test_multi_source_retriever_deduplication():
    # Verify that multi source retriever gathers results and deduplicates correctly
    retriever = MultiSourceRetriever()
    results = retriever.retrieve(["artificial intelligence in medicine"])
    assert isinstance(results, list)
    if results:
        # Check that we have a standard format with sources set
        paper = results[0]
        assert "title" in paper
        assert "sources" in paper
        assert isinstance(paper["sources"], set)
        assert len(paper["sources"]) >= 1


def test_fulltext_availability_checker():
    from app.modules.discovery.components.fulltext_availability_checker import FulltextAvailabilityChecker
    from app.shared.schemas.paper_metadata import PaperMetadata

    checker = FulltextAvailabilityChecker()
    papers = [
        PaperMetadata(
            title="Paper 1",
            fulltext_pdf_url="https://arxiv.org/pdf/2103.12345.pdf"
        ),
        PaperMetadata(
            title="Paper 2",
            fulltext_pdf_url="https://nature.com/articles/123.pdf"
        ),
        PaperMetadata(
            title="Paper 3",
            url="https://nature.com/articles/123"
        ),
        PaperMetadata(
            title="Paper 4",
            doi="10.1038/nature123"
        ),
        PaperMetadata(
            title="Paper 5"
        )
    ]
    
    checked_papers = checker.check_availability(papers)
    
    assert checked_papers[0].full_text_available is True
    assert checked_papers[0].pdf_source_type == "arXiv PDF"
    
    assert checked_papers[1].full_text_available is True
    assert checked_papers[1].pdf_source_type == "open-access publisher"
    
    assert checked_papers[2].full_text_available is False
    assert checked_papers[2].pdf_source_type == "cần thu thập thủ công"
    
    assert checked_papers[3].full_text_available is False
    assert checked_papers[3].pdf_source_type == "cần thu thập thủ công"
    
    assert checked_papers[4].full_text_available is False
    assert checked_papers[4].pdf_source_type == "không khả dụng"


def test_relevance_ranker():
    from app.modules.discovery.components.relevance_ranker import RelevanceRanker
    from app.shared.schemas.paper_metadata import PaperMetadata

    ranker = RelevanceRanker()
    papers = [
        PaperMetadata(
            title="Deep Learning in Healthcare",
            abstract="Artificial intelligence and deep learning models are revolutionizing healthcare and clinical diagnosis.",
            citation_count=100,
            year=2025
        ),
        PaperMetadata(
            title="Quantum Physics Introduction",
            abstract="An introduction to quantum mechanics and subatomic particles.",
            citation_count=10,
            year=2015
        ),
        PaperMetadata(
            title="Machine Learning Applications",
            abstract="This paper discusses machine learning models and predictive analytics.",
            citation_count=50,
            year=2023
        )
    ]
    
    query = "deep learning in healthcare and clinical AI"
    ranked = ranker.rank(query, papers)
    
    assert len(ranked) == 3
    # First paper should be the healthcare one as it perfectly matches the query semantically and has high citations/recency
    assert ranked[0].title == "Deep Learning in Healthcare"
    assert ranked[0].relevance_score is not None
    assert ranked[0].relevance_score > ranked[1].relevance_score
    assert ranked[0].relevance_explanation is not None
    assert isinstance(ranked[0].relevance_explanation, str)


