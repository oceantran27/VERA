from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.models import (
    CanonicalConcept,
    EntityMention,
    Paper,
    RelatedWorkDraft,
    RhetoricalType,
    SearchResults,
    SentenceUnit,
)
from app.services import pipeline as pipeline_module
from app.services.concept_graph import ConceptGraphResult
from app.services.hierarchy_resolution import paper_relations
from app.services.pipeline import ResearchPipeline, extract_paper_units, units_to_claims


def _papers(count: int = 3) -> list[Paper]:
    return [Paper(id=f"p{i}", title=f"Paper {i}", abstract=f"Abstract {i}", source="arxiv") for i in range(count)]


def _unit(paper_id: str, unit_id: str = "s1.1", mentions: list[EntityMention] | None = None) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id,
        paper_id=paper_id,
        sentence_id=1,
        parent_start=0,
        parent_end=10,
        text=f"unit of {paper_id}",
        role=RhetoricalType.METHOD,
        mentions=mentions or [],
    )


def _mention(text: str, entity_type: str, concept_id: str) -> EntityMention:
    return EntityMention(text=text, entity_type=entity_type, span=(0, len(text)), concept_id=concept_id)


def _concept(concept_id: str, text: str, entity_type: str) -> CanonicalConcept:
    return CanonicalConcept(
        concept_id=concept_id, member_mentions=[_mention(text, entity_type, concept_id)], definition=text
    )


async def _noop_status(event) -> None:
    pass


def _pipeline(unit_extractor, writer) -> ResearchPipeline:
    papers = _papers()

    class FakeSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            return SearchResults(papers=papers, warnings=[])

    class FakeArtifactStore:
        async def store_papers(self, *args, **kwargs) -> None:
            pass

        async def store_report(self, *args, **kwargs) -> None:
            pass

    return ResearchPipeline(
        settings=Settings(llm_api_key="test-key", outline_enabled=False),
        search_agent=FakeSearchAgent(),
        unit_extractor=unit_extractor,
        writer_agent=writer,
        artifact_store=FakeArtifactStore(),
    )


def _writer() -> MagicMock:
    return MagicMock(return_value=RelatedWorkDraft(markdown="## Related Work"))


@pytest.mark.anyio
async def test_pipeline_carries_units_through_the_concept_graph(monkeypatch) -> None:
    graph_inputs: list[dict] = []

    def fake_graph(units_by_paper, settings, llm=None):
        graph_inputs.append(units_by_paper)
        units = [u for items in units_by_paper.values() for u in items]
        return ConceptGraphResult(units=units, concepts=[_concept("c1", "BERT", "Method")])

    monkeypatch.setattr(pipeline_module, "build_concept_graph", fake_graph)
    writer = _writer()
    pipeline = _pipeline(lambda paper, settings: ([_unit(paper.id)], [f"warn {paper.id}"]), writer)

    report = await pipeline.run("r1", "question", _noop_status)

    assert [u.paper_id for u in report.units] == ["p0", "p1", "p2"]
    assert report.extractions == []
    assert [c.concept_id for c in report.concepts] == ["c1"]
    assert sorted(graph_inputs[0]) == ["p0", "p1", "p2"]
    assert "Paper p1: warn p1" in report.warnings
    # the flat writer still gets the units, as pseudo-claims
    writer_claims = writer.call_args.args[1]
    assert [c.claim_id for c in writer_claims] == ["p0:s1.1", "p1:s1.1", "p2:s1.1"]


@pytest.mark.anyio
async def test_extraction_failure_of_one_paper_is_isolated(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "build_concept_graph",
        lambda units_by_paper, settings, llm=None: ConceptGraphResult(
            units=[u for items in units_by_paper.values() for u in items]
        ),
    )

    def extractor(paper, settings):
        if paper.id == "p1":
            raise RuntimeError("llm down")
        return [_unit(paper.id)], []

    report = await _pipeline(extractor, _writer()).run("r1", "question", _noop_status)

    assert [u.paper_id for u in report.units] == ["p0", "p2"]
    assert any("ExtractionAgent failed for paper p1" in w and "llm down" in w for w in report.warnings)


@pytest.mark.anyio
async def test_dropped_concept_graph_keeps_the_run_without_concepts(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "build_concept_graph",
        lambda units_by_paper, settings, llm=None: ConceptGraphResult(
            units=[u for items in units_by_paper.values() for u in items],
            warnings=["concept graph dropped"],
            graph_dropped=True,
        ),
    )

    report = await _pipeline(lambda paper, settings: ([_unit(paper.id)], []), _writer()).run(
        "r1", "question", _noop_status
    )

    assert report.concepts == []
    assert "concept graph dropped" in report.warnings
    assert report.synthesis.open_gaps == []
    assert len(report.units) == 3


@pytest.mark.anyio
async def test_no_units_skips_the_concept_graph(monkeypatch) -> None:
    called = MagicMock()
    monkeypatch.setattr(pipeline_module, "build_concept_graph", called)

    report = await _pipeline(lambda paper, settings: ([], []), _writer()).run("r1", "question", _noop_status)

    called.assert_not_called()
    assert report.units == [] and report.concepts == []


def test_extract_paper_units_chains_the_three_steps(monkeypatch) -> None:
    paper = Paper(id="p0", title="t", abstract="A sentence.", source="arxiv")
    base = _unit("p0")
    with_role = base.model_copy(update={"role": RhetoricalType.RESULT})
    with_mentions = with_role.model_copy(update={"mentions": [_mention("A", "Method", "c")]})

    class Result:
        def __init__(self, units, warnings):
            self.units, self.warnings = units, warnings

    seen: dict = {}
    monkeypatch.setattr(pipeline_module, "decompose_abstract", lambda *a: Result([base], ["w1"]))

    def roles(paper_id, units, settings, llm):
        seen["roles_in"] = units
        return Result([with_role], ["w2"])

    def mentions(paper_id, units, settings, llm):
        seen["mentions_in"] = units
        return Result([with_mentions], ["w3"])

    monkeypatch.setattr(pipeline_module, "assign_roles", roles)
    monkeypatch.setattr(pipeline_module, "extract_mentions", mentions)

    units, warnings = extract_paper_units(paper, Settings(llm_api_key="test-key"))

    assert units == [with_mentions] and warnings == ["w1", "w2", "w3"]
    assert seen["roles_in"] == [base] and seen["mentions_in"] == [with_role]


def test_extract_paper_units_stops_when_no_unit_is_produced(monkeypatch) -> None:
    class Result:
        units: list = []
        warnings = ["empty"]

    monkeypatch.setattr(pipeline_module, "decompose_abstract", lambda *a: Result())
    monkeypatch.setattr(pipeline_module, "assign_roles", MagicMock(side_effect=AssertionError("not called")))

    units, warnings = extract_paper_units(
        Paper(id="p0", title="t", abstract="", source="arxiv"), Settings(llm_api_key="test-key")
    )

    assert units == [] and warnings == ["empty"]


def test_units_to_claims_defaults_missing_role_to_other() -> None:
    unit = _unit("p0").model_copy(update={"role": None})
    claim = units_to_claims([unit])[0]
    assert claim.rhetorical_type == RhetoricalType.OTHER and claim.paper_id == "p0"


def test_paper_relations_from_shared_concepts() -> None:
    concepts = [
        _concept("m1", "BERT", "Method"),
        _concept("m2", "LSTM", "Method"),
        _concept("t1", "NER", "Task"),
        _concept("t2", "QA", "Task"),
    ]
    units = [
        _unit("a", mentions=[_mention("BERT", "Method", "m1"), _mention("NER", "Task", "t1")]),
        _unit("b", mentions=[_mention("LSTM", "Method", "m2"), _mention("NER", "Task", "t1")]),
        _unit("c", mentions=[_mention("BERT", "Method", "m1"), _mention("QA", "Task", "t2")]),
    ]

    relations = {(r.paper_a, r.paper_b): (r.kind, r.concept_name) for r in paper_relations(units, concepts)}

    assert relations == {
        ("a", "b"): ("alternative", "NER"),
        ("a", "c"): ("same_method", "BERT"),
    }
