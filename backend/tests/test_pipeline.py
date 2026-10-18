from __future__ import annotations

import time
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import Paper, QueryPlan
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
    assert loose.endswith("AND cat:cs.*")


@pytest.mark.anyio
async def test_semantic_scholar_always_filters_to_cs_and_retries_the_raw_question_once_when_empty() -> None:
    calls: list[dict] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"data": []}

    class FakeClient:
        async def get(self, url, params=None, headers=None):
            calls.append(params)
            return FakeResponse()

    agent = SearchAgent()
    agent.S2_REQUEST_GAP_SECONDS = 0
    papers = await agent._search_semantic_scholar(FakeClient(), BEAM_Q, 10)

    assert papers == []
    assert [call["query"] for call in calls] == [SearchAgent._clean_query(BEAM_Q), BEAM_Q]
    assert all(call["fieldsOfStudy"] == "Computer Science" for call in calls)


def test_request_gaps_and_scope_defaults() -> None:
    assert SearchAgent.S2_REQUEST_GAP_SECONDS == 1.5
    assert SearchAgent.ARXIV_REQUEST_GAP_SECONDS == 3.5
    assert "restrict_to_cs" not in SearchAgent.__init__.__code__.co_varnames


def test_extract_terms_does_not_truncate_unless_asked_and_keeps_priority_terms() -> None:
    question = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi top-k"

    assert len(SearchAgent._extract_terms(question)) == 17
    capped = SearchAgent._extract_terms(question, max_terms=12)
    assert len(capped) == 12 and ("top-k", True) in capped


def test_extract_terms_detects_names_by_case_only_when_asked() -> None:
    question = "How does AlexNet compare with ResNet on ImageNet in 2015"

    by_case = dict(SearchAgent._extract_terms(question, use_case=True))
    without_case = dict(SearchAgent._extract_terms(question))

    assert by_case["AlexNet"] and by_case["ResNet"] and by_case["2015"]
    assert not without_case["AlexNet"] and without_case["2015"]


def test_fallback_query_is_capped_and_keeps_named_entities() -> None:
    long_question = "What is " + " ".join(f"w{chr(97 + i) * 2}" for i in range(20)) + " AlexNet"

    terms = SearchAgent._fallback_query(long_question).split()

    assert len(terms) == SearchAgent.MAX_TERMS and "AlexNet" in terms


# --- Query planner (DEC-ARCH-13) ---


def _paper(name: str, source: str = "semantic_scholar") -> Paper:
    return Paper(id=f"{source}-{name}", title=name, abstract="x", source=source)


def test_query_plan_requires_exactly_two_distinct_non_empty_sub_queries() -> None:
    plan = QueryPlan(normalized_query="  beam   search ", sub_queries=["top k sampling", "nucleus sampling"])
    assert plan.queries == ["beam search", "top k sampling", "nucleus sampling"]

    with pytest.raises(ValidationError):
        QueryPlan(normalized_query="a", sub_queries=["b"])
    with pytest.raises(ValidationError):
        QueryPlan(normalized_query="a", sub_queries=["b", "c", "d"])
    with pytest.raises(ValidationError):
        QueryPlan(normalized_query="a", sub_queries=["b", " "])
    with pytest.raises(ValidationError):
        QueryPlan(normalized_query="a b", sub_queries=["A B", "c"])
    with pytest.raises(ValidationError):
        QueryPlan(normalized_query="a", sub_queries=["b", "B"])


def test_repair_plan_appends_named_entities_the_llm_dropped() -> None:
    agent = SearchAgent()
    plan = QueryPlan(
        normalized_query="CNN image classification architectures evolution",
        sub_queries=["AlexNet deep learning history", "Vision Transformers image classification"],
    )

    repaired = agent._repair_plan(ALEXNET_Q, plan)

    assert "ResNet" in repaired.normalized_query
    assert repaired.sub_queries == plan.sub_queries

    complete = QueryPlan(normalized_query="AlexNet ResNet Vision Transformers CNN", sub_queries=["x one", "x two"])
    assert agent._repair_plan(ALEXNET_Q, complete) is complete


def test_planner_settings_defaults() -> None:
    assert Settings.model_fields["search_planner_enabled"].default is True
    assert Settings.model_fields["search_planner_model"].default == "gpt-4o-mini"


@pytest.mark.anyio
async def test_run_sends_all_three_queries_to_each_source() -> None:
    plan = QueryPlan(normalized_query="norm q", sub_queries=["sub one", "sub two"])
    seen: dict[str, list[str]] = {"s2": [], "arxiv": []}

    async def planner(question: str) -> QueryPlan:
        return plan

    async def fake_s2(client, query, limit):
        seen["s2"].append(query)
        return [_paper(f"S2 {query}")]

    async def fake_arxiv(client, query, limit):
        seen["arxiv"].append(query)
        return [_paper(f"AX {query}", "arxiv")]

    agent = SearchAgent(planner=planner)
    agent.S2_REQUEST_GAP_SECONDS = 0
    agent._search_semantic_scholar = fake_s2
    agent._search_arxiv = fake_arxiv

    results = await agent.run("question", limit=10)

    assert seen["s2"] == seen["arxiv"] == ["norm q", "sub one", "sub two"]
    assert results.query_plan == plan
    assert len(results.papers) == 6
    assert results.warnings == []


@pytest.mark.anyio
async def test_run_reports_a_failing_query_as_a_warning_and_keeps_the_rest() -> None:
    plan = QueryPlan(normalized_query="norm q", sub_queries=["sub one", "sub two"])

    async def planner(question: str) -> QueryPlan:
        return plan

    async def flaky_s2(client, query, limit):
        if query == "sub one":
            raise RuntimeError("boom")
        return [_paper(f"S2 {query}")]

    agent = SearchAgent(planner=planner)
    agent.S2_REQUEST_GAP_SECONDS = 0
    agent._search_semantic_scholar = flaky_s2
    agent._search_arxiv = AsyncMock(return_value=[])

    results = await agent.run("question", limit=10)

    assert [p.title for p in results.papers] == ["S2 norm q", "S2 sub two"]
    assert results.warnings == ["Semantic Scholar search failed for 1 of 3 queries: boom"]


@pytest.mark.anyio
async def test_run_falls_back_to_the_single_question_when_the_planner_fails() -> None:
    async def planner(question: str) -> QueryPlan:
        raise RuntimeError("no api key")

    queries: list[str] = []

    async def fake_s2(client, query, limit):
        queries.append(query)
        return [_paper("only")]

    agent = SearchAgent(planner=planner)
    agent._search_semantic_scholar = fake_s2
    agent._search_arxiv = AsyncMock(return_value=[])

    results = await agent.run("my question", limit=10)

    assert queries == ["my question"]
    assert results.query_plan is None
    assert results.warnings == ["Query planner failed, using a single keyword query: no api key"]


@pytest.mark.anyio
async def test_plan_is_cached_per_question_and_model(tmp_path) -> None:
    settings = Settings().model_copy(
        update={"search_plan_cache_path": str(tmp_path / "plans.json"), "search_planner_enabled": True}
    )
    plan = QueryPlan(normalized_query="norm q", sub_queries=["sub one", "sub two"])
    calls: list[str] = []

    async def planner(question: str) -> QueryPlan:
        calls.append(question)
        return plan

    first = SearchAgent(settings=settings, planner=planner)
    assert await first._plan("question", []) == plan

    async def must_not_run(question: str) -> QueryPlan:
        raise AssertionError("cached plan expected")

    second = SearchAgent(settings=settings, planner=must_not_run)
    assert await second._plan("question", []) == plan
    assert calls == ["question"]


def _scored(name: str, source: str = "semantic_scholar") -> Paper:
    """A paper whose abstract is its name, so `_FakeEmbedder` can look the score up."""
    return Paper(id=f"{source}-{name}", title=f"Title of {name}", abstract=name, source=source)


class _FakeEmbedder:
    """Query vector [1, 0]; a paper whose abstract maps to score s gets [s, sqrt(1 - s^2)] so cosine == s."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.texts: list[str] = []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.texts = texts
        vectors = [[1.0, 0.0]]
        for text in texts[1:]:
            score = self.scores[text]
            vectors.append([score, (1 - score * score) ** 0.5])
        return vectors


@pytest.mark.anyio
async def test_rank_papers_keeps_top_by_cosine_on_abstract_regardless_of_which_query_found_them() -> None:
    per_query = [[_scored("A"), _scored("B"), _scored("C")], [_scored("D")], [_scored("E")]]
    embedder = _FakeEmbedder({"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.1, "E": 0.2})
    agent = SearchAgent(embedder=embedder)

    papers = await agent._rank_papers("norm q", per_query, limit=3, warnings=[])

    assert [p.abstract for p in papers] == ["A", "B", "C"]  # no slot is reserved for the sub-queries' papers
    assert embedder.texts == ["norm q", "A", "B", "C", "D", "E"]  # abstract only, no title


@pytest.mark.anyio
async def test_rank_papers_returns_everything_without_embedding_when_few_candidates() -> None:
    class ExplodingEmbedder:
        async def embed_texts(self, texts):
            raise AssertionError("not needed")

    agent = SearchAgent(embedder=ExplodingEmbedder())

    papers = await agent._rank_papers("q", [[_paper("A")], [_paper("B")], [_paper("A")]], limit=10, warnings=[])

    assert [p.title for p in papers] == ["A", "B"]


@pytest.mark.anyio
async def test_rank_papers_round_robins_when_embedding_fails() -> None:
    class BrokenEmbedder:
        async def embed_texts(self, texts):
            raise RuntimeError("no model")

    per_query = [[_paper("A"), _paper("B")], [_paper("C"), _paper("D")], [_paper("E"), _paper("F")]]
    warnings: list[str] = []

    papers = await SearchAgent(embedder=BrokenEmbedder())._rank_papers("q", per_query, limit=4, warnings=warnings)

    assert [p.title for p in papers] == ["A", "C", "E", "B"]
    assert warnings == ["Embedding failed (no model); merging candidates round-robin instead of by cosine."]


@pytest.mark.anyio
async def test_run_ranks_by_the_raw_question_when_the_planner_failed() -> None:
    async def planner(question: str) -> QueryPlan:
        raise RuntimeError("no api key")

    async def fake_s2(client, query, limit):
        return [_scored(name) for name in "ABC"]

    embedder = _FakeEmbedder({"A": 0.1, "B": 0.9, "C": 0.5})
    agent = SearchAgent(planner=planner, embedder=embedder)
    agent._search_semantic_scholar = fake_s2
    agent._search_arxiv = AsyncMock(return_value=[])

    results = await agent.run("my question", limit=2)

    assert [p.abstract for p in results.papers] == ["B", "C"]
    assert embedder.texts[0] == "my question"


@pytest.mark.anyio
async def test_run_raises_a_scope_message_when_no_paper_is_found() -> None:
    agent = SearchAgent()
    agent._search_semantic_scholar = AsyncMock(return_value=[])
    agent._search_arxiv = AsyncMock(return_value=[])

    with pytest.raises(RuntimeError, match="within the system scope"):
        await agent.run("question", limit=10)


@pytest.mark.anyio
async def test_arxiv_requests_are_spaced_by_the_configured_gap() -> None:
    agent = SearchAgent()
    agent.ARXIV_REQUEST_GAP_SECONDS = 0.05

    started = time.perf_counter()
    for _ in range(3):
        await agent._arxiv_throttle()
    elapsed = time.perf_counter() - started

    assert elapsed >= 0.09


def test_dedupe_collapses_the_same_paper_across_sources_despite_title_markup() -> None:
    from_s2 = Paper(id="s2", title="Best-k Search Algorithm for Neural Text Generation", abstract="a", source="semantic_scholar", doi="10.1/x")
    from_arxiv = Paper(id="ax", title="Best-$k$ Search Algorithm for Neural Text Generation", abstract="a", source="arxiv")
    other = Paper(id="o", title="Something else", abstract="a", source="arxiv")

    deduped = SearchAgent._dedupe_and_limit([from_s2, from_arxiv, other], limit=10)

    assert [paper.id for paper in deduped] == ["s2", "o"]


@pytest.mark.anyio
async def test_rank_papers_does_not_spend_slots_on_cross_source_duplicates() -> None:
    s2 = Paper(id="s2", title="Same Paper", abstract="x", source="semantic_scholar", doi="10.1/x")
    ax = Paper(id="ax", title="Same  Paper", abstract="x", source="arxiv")
    per_query = [[s2, ax], [_paper("B")], [_paper("C")]]

    papers = await SearchAgent()._rank_papers("norm q", per_query, limit=10, warnings=[])

    assert [p.id for p in papers] == ["s2", "semantic_scholar-B", "semantic_scholar-C"]


@pytest.mark.anyio
async def test_semantic_scholar_retries_once_after_http_429() -> None:
    class FakeResponse:
        def __init__(self, status_code: int, data=None) -> None:
            self.status_code = status_code
            self.headers = {}
            self._data = data or []

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return {"data": self._data}

    responses = [FakeResponse(429), FakeResponse(200, [{"paperId": "p1", "title": "T", "abstract": "A"}])]
    calls: list[dict] = []

    class FakeClient:
        async def get(self, url, params=None, headers=None):
            calls.append(params)
            return responses[len(calls) - 1]

    agent = SearchAgent()
    agent.S2_RETRY_DELAY_SECONDS = 0.0
    agent.S2_REQUEST_GAP_SECONDS = 0

    papers = await agent._search_semantic_scholar(FakeClient(), BEAM_Q, 10)

    assert [p.id for p in papers] == ["p1"]
    assert len(calls) == 2


@pytest.mark.anyio
async def test_semantic_scholar_gives_up_after_a_second_http_429() -> None:
    class FakeResponse:
        status_code = 429
        headers: dict = {}

        def raise_for_status(self) -> None:
            raise RuntimeError("HTTP 429")

    calls: list[dict] = []

    class FakeClient:
        async def get(self, url, params=None, headers=None):
            calls.append(params)
            return FakeResponse()

    agent = SearchAgent()
    agent.S2_RETRY_DELAY_SECONDS = 0.0
    agent.S2_REQUEST_GAP_SECONDS = 0

    with pytest.raises(RuntimeError, match="HTTP 429"):
        await agent._search_semantic_scholar(FakeClient(), BEAM_Q, 10)

    assert len(calls) == 2  # one send, one re-send; no retry with the raw question


@pytest.mark.anyio
async def test_semantic_scholar_requests_are_spaced_by_the_configured_gap() -> None:
    agent = SearchAgent()
    agent.S2_REQUEST_GAP_SECONDS = 0.05

    started = time.perf_counter()
    for _ in range(3):
        await agent._s2_throttle()
    elapsed = time.perf_counter() - started

    assert elapsed >= 0.09


# --- Planner prompt v2 (DEC-ARCH-15) ---


def _planner_doc_examples() -> list[dict]:
    import json
    import re

    from app.services.search import QueryPlannerSignature

    found = re.findall(r'\{"normalized_query".*?\]\}', QueryPlannerSignature.__doc__, flags=re.DOTALL)
    return [json.loads(text) for text in found if "<string>" not in text]


def test_planner_prompt_examples_are_valid_plans_and_add_no_new_words() -> None:
    examples = _planner_doc_examples()

    assert len(examples) == 3
    for example in examples:
        plan = QueryPlan.model_validate(example)
        allowed = {word[:5] for word in plan.normalized_query.lower().split()}
        for sub_query in plan.sub_queries:
            assert {word[:5] for word in sub_query.lower().split()} <= allowed


def test_planner_signature_keeps_the_three_cases_and_a_single_json_output_field() -> None:
    from app.services.search import QueryPlannerSignature

    assert list(QueryPlannerSignature.output_fields) == ["plan_json"]
    for marker in ("Case 1", "Case 2", "Case 3", "Do not expand acronyms"):
        assert marker in QueryPlannerSignature.__doc__


def test_planner_prompt_version_is_part_of_the_cache_key(monkeypatch) -> None:
    from app.services import search

    assert search.PLANNER_PROMPT_VERSION == "v2"
    current = search._plan_cache_key("question", "model")
    monkeypatch.setattr(search, "PLANNER_PROMPT_VERSION", "v1")
    assert search._plan_cache_key("question", "model") != current


@pytest.mark.anyio
async def test_plan_queries_parses_only_plan_json_and_ignores_the_reasoning_field(monkeypatch) -> None:
    import dspy
    from dspy.utils import DummyLM

    from app.services import search

    lm = DummyLM(
        [
            {
                "reasoning": 'Case 3. Draft {"normalized_query": "wrong"} then fix.',
                "plan_json": '{"normalized_query": "norm q", "sub_queries": ["sub one", "sub two"]}',
            }
        ]
    )
    monkeypatch.setattr(search, "dspy_context", lambda _settings: dspy.context(lm=lm))

    plan = await search.plan_queries("question", Settings())

    assert plan == QueryPlan(normalized_query="norm q", sub_queries=["sub one", "sub two"])
