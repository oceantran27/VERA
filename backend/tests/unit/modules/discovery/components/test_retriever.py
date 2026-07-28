import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.infrastructure.llm.provider import BaseLLMProvider
from app.modules.discovery.components.query_decomposer import QueryDecomposer, QueryDecompositionOutput
from app.modules.discovery.router import get_discovery_service
from app.modules.discovery.service import Layer1DiscoveryService


class DummyMockProvider(BaseLLMProvider):
    def complete(self, prompt, system_prompt=None, temperature=0.0, **kwargs):
        return ""

    def generate_structured_output(self, prompt, response_schema, system_prompt=None, temperature=0.0, **kwargs):
        # Extract research question if formatted in prompt
        q = "What methods reduce hallucination in scientific literature synthesis?"
        if '"' in prompt:
            parts = prompt.split('"')
            if len(parts) >= 2:
                q = parts[1]
        return QueryDecompositionOutput(
            sub_queries=[q],
            rationale="Mock LLM decomposition",
        )


@pytest.fixture(autouse=True)
def override_discovery_service():
    """Inject dummy mock provider into discovery service dependency for API tests."""
    mock_decomposer = QueryDecomposer(llm_provider=DummyMockProvider())
    mock_service = Layer1DiscoveryService(query_decomposer=mock_decomposer)
    app.dependency_overrides[get_discovery_service] = lambda: mock_service
    yield
    app.dependency_overrides.clear()


def test_discovery_routes_are_registered():
    route_paths = {route.path for route in app.routes}

    assert "/health" in route_paths
    assert "/ready" in route_paths
    assert "/api/v1/discovery-runs" in route_paths
    assert "/api/v1/discovery-runs/{discovery_run_id}" in route_paths
    assert "/api/v1/papers" in route_paths


def test_discovery_run_endpoint_returns_structured_response(capsys):
    client = TestClient(app)

    create_response = client.post(
        "/api/v1/discovery-runs",
        json={
            "research_question": "   What methods reduce hallucination in scientific literature synthesis?   "
        },
    )
    assert create_response.status_code == 201

    payload = create_response.json()
    assert payload["status"] in ["COMPLETED", "COMPLETED_WITH_WARNINGS"]
    assert payload["research_question"] == "What methods reduce hallucination in scientific literature synthesis?"
    assert payload["discovery_run_id"].startswith("DR-")
    assert 1 <= len(payload["queries"]) <= 3
    assert payload["queries"][0]["query_id"] == "Q1"
    assert (
        payload["queries"][0]["query_text"]
        == "What methods reduce hallucination in scientific literature synthesis?"
    )

    if payload["papers"]:
        assert "pdf_url" not in payload["papers"][0]
        assert "full_text_status" not in payload["papers"][0]

    captured = capsys.readouterr().out
    assert "[discovery] === START DISCOVERY RUN ===" in captured
    assert "[discovery] Stage 1" in captured
    assert "[discovery] Stage 2" in captured
    assert "[discovery] Stage 3" in captured
    assert "[discovery] Stage 4" in captured
    assert "[discovery] Stage 5" in captured
    assert "[discovery] === DISCOVERY RUN COMPLETED SUCCESSFULLY ===" in captured


def test_long_question_decomposes_into_subqueries():
    client = TestClient(app)

    response = client.post(
        "/api/v1/discovery-runs",
        json={
            "research_question": (
                "What methods reduce hallucination in scientific literature synthesis "
                "when combining retrieval augmentation with evidence-grounded generation "
                "for long-form scientific summarization pipelines?"
            )
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert 1 <= len(payload["queries"]) <= 3
    assert payload["queries"][0]["query_id"] == "Q1"


def test_discovery_run_endpoint_rejects_empty_question():
    client = TestClient(app)

    response = client.post(
        "/api/v1/discovery-runs",
        json={"research_question": "   "},
    )

    assert response.status_code == 400
    assert "research_question must contain at least one non-whitespace character" in response.json()[
        "detail"
    ]


def test_existing_discovery_routes_remain_unimplemented():
    client = TestClient(app)

    get_run_response = client.get("/api/v1/discovery-runs/DR-001")
    assert get_run_response.status_code == 501

    get_paper_response = client.get("/api/v1/papers", params={"doi": "10.1234/example"})
    assert get_paper_response.status_code == 501


def test_relevance_ranker_multi_factor():
    from app.modules.discovery.components.relevance_ranker import RelevanceRanker

    ranker = RelevanceRanker()
    candidates = [
        {
            "doi": "10.1000/old_low_cite",
            "title": "Hallucination reduction methods in scientific synthesis",
            "abstract": "Methods for reducing hallucination in scientific synthesis using retrieval.",
            "published_date": "2015-01-01",
            "citation_count": 5,
        },
        {
            "doi": "10.1000/new_high_cite",
            "title": "Hallucination reduction methods in scientific synthesis",
            "abstract": "Methods for reducing hallucination in scientific synthesis using retrieval.",
            "published_date": "2025-01-01",
            "citation_count": 100,
        },
    ]

    ranked = ranker.rank(
        research_question="What methods reduce hallucination in scientific literature synthesis?",
        candidates=candidates,
        max_papers=2,
    )

    assert len(ranked) == 2
    # The newer paper with higher citation count should rank first
    assert ranked[0]["doi"] == "10.1000/new_high_cite"
    assert ranked[0]["relevance_score"] > ranked[1]["relevance_score"]
    assert "score_components" in ranked[0]


def test_query_decomposer_up_to_3_queries():
    decomposer = QueryDecomposer(llm_provider=DummyMockProvider())
    sub_queries = decomposer.decompose(
        "What methods reduce hallucination in scientific literature synthesis when combining retrieval augmentation with evidence-grounded generation?"
    )

    assert 1 <= len(sub_queries) <= 3


@pytest.mark.anyio
async def test_multi_source_retriever_primary_and_hard_cap():
    from app.modules.discovery.components.multi_source_retriever import MultiSourceRetriever

    retriever = MultiSourceRetriever()
    items = await retriever.retrieve_for_subquery(
        query_id="Q1",
        query_text="hallucination reduction scientific literature synthesis",
        limit=10,
    )

    assert len(items) <= 10
    if items:
        assert "retrieval_mode" in items[0]


def test_query_decomposer_llm_structured_output():
    class TestMockProvider(BaseLLMProvider):
        def complete(self, prompt, system_prompt=None, temperature=0.0, **kwargs):
            return ""

        def generate_structured_output(self, prompt, response_schema, system_prompt=None, temperature=0.0, **kwargs):
            assert temperature == 0.0
            assert "Few-Shot Examples" in system_prompt
            return QueryDecompositionOutput(
                sub_queries=[
                    "What methods reduce hallucination in scientific literature synthesis?",
                    "hallucination reduction scientific synthesis",
                    "retrieval augmentation evidence grounded generation",
                    "extra sub query to test max 3 clamp",
                ],
                rationale="Mock LLM decomposition",
            )

    mock_provider = TestMockProvider()
    decomposer = QueryDecomposer(llm_provider=mock_provider)
    queries = decomposer.decompose("What methods reduce hallucination in scientific literature synthesis?")

    assert len(queries) == 3
    assert queries[0] == "What methods reduce hallucination in scientific literature synthesis?"
    assert queries[1] == "hallucination reduction scientific synthesis"
    assert queries[2] == "retrieval augmentation evidence grounded generation"


def test_query_decomposer_raises_exception_on_llm_failure():
    from app.core.exceptions import QueryDecompositionError

    class FailingMockProvider(BaseLLMProvider):
        def complete(self, prompt, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("API key missing or rate limit error")

        def generate_structured_output(self, prompt, response_schema, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("API key missing or rate limit error")

    failing_provider = FailingMockProvider()
    decomposer = QueryDecomposer(llm_provider=failing_provider)

    with pytest.raises(QueryDecompositionError) as exc_info:
        decomposer.decompose("What methods reduce hallucination in scientific literature synthesis?")

    assert "Query decomposition failed during LLM execution" in str(exc_info.value)


@pytest.mark.anyio
async def test_service_raises_exception_when_query_decomposition_fails():
    from app.core.exceptions import QueryDecompositionError
    from app.modules.discovery.schemas import DiscoveryRunCreateRequest
    from app.modules.discovery.service import Layer1DiscoveryService

    class FailingMockProvider(BaseLLMProvider):
        def complete(self, prompt, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("LLM connection timeout")

        def generate_structured_output(self, prompt, response_schema, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("LLM connection timeout")

    failing_decomposer = QueryDecomposer(llm_provider=FailingMockProvider())
    service = Layer1DiscoveryService(query_decomposer=failing_decomposer)

    request = DiscoveryRunCreateRequest(research_question="What methods reduce hallucination in scientific literature synthesis?")

    with pytest.raises(QueryDecompositionError) as exc_info:
        await service.create_discovery_run(request)

    assert "LLM connection timeout" in str(exc_info.value)


def test_endpoint_returns_http_500_on_query_decomposition_failure():
    from app.core.exceptions import QueryDecompositionError

    class FailingMockProvider(BaseLLMProvider):
        def complete(self, prompt, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("LLM connection error")

        def generate_structured_output(self, prompt, response_schema, system_prompt=None, temperature=0.0, **kwargs):
            raise RuntimeError("LLM connection error")

    failing_service = Layer1DiscoveryService(query_decomposer=QueryDecomposer(llm_provider=FailingMockProvider()))
    app.dependency_overrides[get_discovery_service] = lambda: failing_service

    client = TestClient(app)
    response = client.post(
        "/api/v1/discovery-runs",
        json={"research_question": "What methods reduce hallucination in scientific literature synthesis?"},
    )

    assert response.status_code == 500
    payload = response.json()
    assert payload["error_code"] == "QueryDecompositionError"
    assert "LLM connection error" in payload["detail"]

    app.dependency_overrides.clear()



