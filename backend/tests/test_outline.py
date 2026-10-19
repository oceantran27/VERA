from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import (
    GENERAL_CONTEXT_SECTION,
    AssignmentDraft,
    Claim,
    ConsistencyReport,
    Outline,
    OutlinePlan,
    OutlineSection,
    Paper,
    PaperAssignment,
    RelatedWorkDraft,
    RhetoricalType,
    SearchResults,
    SynthesisOutput,
)
from app.services import outline as outline_module
from app.services.outline import (
    OUTLINE_PROMPT_VERSION,
    OutlinePlannerSignature,
    PaperAssignmentSignature,
    _outline_cache_key,
    build_outline,
)
from app.services.pipeline import ResearchPipeline


def _section(name: str) -> OutlineSection:
    return OutlineSection(name=name, definition=f"{name} definition", criteria=f"{name} criteria")


def _papers(count: int = 10) -> list[Paper]:
    return [Paper(id=f"p{i}", title=f"Paper {i}", abstract=f"Abstract {i}", source="arxiv") for i in range(count)]


def _settings(tmp_path, **extra) -> Settings:
    return Settings(llm_api_key="test-key", outline_cache_path=str(tmp_path / "outlines.json"), **extra)


TRUTH = {
    **{f"p{i}": "A" for i in range(0, 4)},
    **{f"p{i}": "B" for i in range(4, 7)},
    **{f"p{i}": "C" for i in range(7, 9)},
    "p9": GENERAL_CONTEXT_SECTION,
}


def _planner(names=("A", "B", "C")):
    def plan(question, papers, max_sections) -> OutlinePlan:
        return OutlinePlan(sections=[_section(name) for name in names])

    return plan


def _assigner(overrides=None, secondary=None):
    """Return TRUTH unless overrides[(first_section_name, paper_id)] says otherwise."""
    overrides = overrides or {}
    secondary = secondary or {}
    calls: list[tuple[str, str]] = []

    def assign(question, sections, paper) -> AssignmentDraft:
        calls.append((sections[0].name, paper.id))
        primary = overrides.get((sections[0].name, paper.id), TRUTH[paper.id])
        return AssignmentDraft(primary_section=primary, secondary_sections=secondary.get(paper.id, []))

    assign.calls = calls  # type: ignore[attr-defined]
    return assign


# --- DTO validation ---


def test_outline_requires_two_papers_per_section() -> None:
    assignments = [PaperAssignment(paper_id="p0", primary_section="A"), PaperAssignment(paper_id="p1", primary_section="B")]
    with pytest.raises(ValidationError, match="fewer than 2"):
        Outline(sections=[_section("A"), _section("B")], assignments=assignments)


def test_outline_rejects_unknown_section_duplicate_names_and_repeated_papers() -> None:
    two = [PaperAssignment(paper_id=f"p{i}", primary_section="A") for i in range(2)]
    with pytest.raises(ValidationError, match="unknown primary"):
        Outline(sections=[_section("A")], assignments=[*two, PaperAssignment(paper_id="p2", primary_section="Z")])
    with pytest.raises(ValidationError, match="unique"):
        Outline(sections=[_section("A"), _section("a")], assignments=two)
    with pytest.raises(ValidationError, match="exactly once"):
        Outline(sections=[_section("A")], assignments=[*two, PaperAssignment(paper_id="p0", primary_section="A")])


def test_general_context_name_is_reserved_and_exempt_from_minimum() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        _section(GENERAL_CONTEXT_SECTION)
    outline = Outline(
        sections=[],
        assignments=[PaperAssignment(paper_id="p0", primary_section=GENERAL_CONTEXT_SECTION)],
    )
    assert outline.assignments[0].primary_section == GENERAL_CONTEXT_SECTION


# --- build_outline ---


@pytest.mark.anyio
async def test_build_outline_assigns_all_papers_and_reports_diagnostics(tmp_path) -> None:
    papers = _papers()
    assigner = _assigner(secondary={"p4": ["A"]})
    outline = await build_outline("q", papers, _settings(tmp_path), planner=_planner(), assigner=assigner)

    assert [a.paper_id for a in outline.assignments] == [p.id for p in papers]  # input order preserved
    assert {a.paper_id: a.primary_section for a in outline.assignments} == TRUTH
    assert outline.assignments[4].secondary_sections == ["A"]
    assert outline.diagnostics["order_agreement_rate"] == 1.0
    assert outline.diagnostics["secondary_rate"] == 0.1
    assert outline.diagnostics["general_context_rate"] == 0.1
    assert outline.diagnostics["sections_final"] == 3
    assert outline.prompt_version == OUTLINE_PROMPT_VERSION
    assert len(assigner.calls) == 20  # forward + reversed pass, no third pass when they agree


@pytest.mark.anyio
async def test_disagreement_is_resolved_by_third_pass_majority(tmp_path) -> None:
    # reversed pass starts with "C", rotated pass starts with "B"
    assigner = _assigner(overrides={("C", "p0"): "B"})
    outline = await build_outline("q", _papers(), _settings(tmp_path), planner=_planner(), assigner=assigner)

    p0 = outline.assignments[0]
    assert p0.primary_section == "A" and not p0.order_agreement and not p0.low_confidence
    assert outline.diagnostics["order_agreement_rate"] == 0.9
    assert ("B", "p0") in assigner.calls and sum(1 for first, _ in assigner.calls if first == "B") == 1


@pytest.mark.anyio
async def test_three_different_answers_use_forward_pass_and_flag_low_confidence(tmp_path) -> None:
    assigner = _assigner(overrides={("C", "p1"): "B", ("B", "p1"): "C"})
    outline = await build_outline("q", _papers(), _settings(tmp_path), planner=_planner(), assigner=assigner)

    p1 = outline.assignments[1]
    assert p1.primary_section == "A" and p1.low_confidence
    assert outline.diagnostics["low_confidence_count"] == 1
    assert any("p1" in warning for warning in outline.warnings)


@pytest.mark.anyio
async def test_section_with_one_paper_moves_to_general_context(tmp_path) -> None:
    assigner = _assigner(
        overrides={(first, "p8"): GENERAL_CONTEXT_SECTION for first in ("A", "B", "C")},
        secondary={"p0": ["C"]},
    )
    outline = await build_outline("q", _papers(), _settings(tmp_path), planner=_planner(), assigner=assigner)

    assert [s.name for s in outline.sections] == ["A", "B"]
    by_id = {a.paper_id: a for a in outline.assignments}
    assert by_id["p7"].primary_section == GENERAL_CONTEXT_SECTION
    assert by_id["p0"].secondary_sections == []  # reference to the removed section is dropped
    assert outline.diagnostics["sections_removed"] == ["C"]
    assert any("'C'" in warning for warning in outline.warnings)


@pytest.mark.anyio
async def test_unknown_section_name_from_assigner_raises_after_retry(tmp_path) -> None:
    calls = []

    def bad_assigner(question, sections, paper) -> AssignmentDraft:
        calls.append(paper.id)
        return AssignmentDraft(primary_section="Nonexistent")

    with pytest.raises(ValueError, match="unknown primary section"):
        await build_outline("q", _papers(), _settings(tmp_path), planner=_planner(), assigner=bad_assigner)
    assert len(calls) >= outline_module.OUTLINE_ATTEMPTS


@pytest.mark.anyio
async def test_planner_section_count_is_bounded_and_retried(tmp_path) -> None:
    answers = [("A", "B", "C", "D", "E", "F"), ("A", "B", "C")]  # first answer exceeds N//2 = 5
    seen = []

    def planner(question, papers, max_sections) -> OutlinePlan:
        seen.append(max_sections)
        return OutlinePlan(sections=[_section(n) for n in answers[len(seen) - 1]])

    outline = await build_outline("q", _papers(), _settings(tmp_path), planner=planner, assigner=_assigner())
    assert seen == [5, 5]
    assert len(outline.sections) == 3


@pytest.mark.anyio
async def test_too_few_papers_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least 4"):
        await build_outline("q", _papers(3), _settings(tmp_path), planner=_planner(), assigner=_assigner())


# --- cache ---


@pytest.mark.anyio
async def test_cached_outline_is_reused_without_llm_calls(tmp_path) -> None:
    settings = _settings(tmp_path)
    first = await build_outline("q", _papers(), settings, planner=_planner(), assigner=_assigner())

    def must_not_run(*args, **kwargs):
        raise AssertionError("LLM must not be called on a cache hit")

    second = await build_outline("q", list(reversed(_papers())), settings, planner=must_not_run, assigner=must_not_run)
    assert second.model_dump() == first.model_dump()


def test_cache_key_depends_on_version_model_question_and_paper_set(monkeypatch) -> None:
    base = _outline_cache_key("q", "m", ["a", "b"])
    assert base == _outline_cache_key("q", "m", ["b", "a"])
    assert base != _outline_cache_key("q", "m2", ["a", "b"])
    assert base != _outline_cache_key("q2", "m", ["a", "b"])
    assert base != _outline_cache_key("q", "m", ["a", "c"])
    monkeypatch.setattr(outline_module, "OUTLINE_PROMPT_VERSION", "v0")
    assert base != _outline_cache_key("q", "m", ["a", "b"])


@pytest.mark.anyio
async def test_corrupt_cache_is_a_warning_not_a_failure(tmp_path) -> None:
    settings = _settings(tmp_path)
    (tmp_path / "outlines.json").write_text("{not json", encoding="utf-8")
    outline = await build_outline("q", _papers(), settings, planner=_planner(), assigner=_assigner())
    assert any("cache unreadable" in warning for warning in outline.warnings)


# --- prompts ---


def test_prompt_signatures_expose_expected_fields() -> None:
    assert list(OutlinePlannerSignature.output_fields) == ["outline_json"]
    assert list(PaperAssignmentSignature.output_fields) == ["assignment_json"]
    assert f'"{GENERAL_CONTEXT_SECTION}"' in PaperAssignmentSignature.__doc__
    assert "arbitrary order" in PaperAssignmentSignature.__doc__


# --- pipeline wiring ---


def _pipeline(outline_builder):
    papers = _papers(4)

    class FakeSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            return SearchResults(papers=papers, warnings=[])

    class FakeArtifactStore:
        async def store_papers(self, *args, **kwargs) -> None:
            pass

        async def store_report(self, *args, **kwargs) -> None:
            pass

    class FakeEdgeAgent:
        async def run(self, claims):
            return [], ConsistencyReport(is_consistent=True)

    return ResearchPipeline(
        settings=Settings(llm_api_key="test-key"),
        search_agent=FakeSearchAgent(),
        extraction_agent=MagicMock(
            side_effect=lambda q, p: [Claim(paper_id=p.id, text=f"claim {p.id}", rhetorical_type=RhetoricalType.RESULT)]
        ),
        concept_agent=AsyncMock(side_effect=lambda papers, claims: (claims, [])),
        edge_agent=FakeEdgeAgent(),
        synthesis_agent=MagicMock(return_value=SynthesisOutput()),
        writer_agent=MagicMock(return_value=RelatedWorkDraft(markdown="## Related Work")),
        artifact_store=FakeArtifactStore(),
        outline_builder=outline_builder,
    )


def _two_section_outline(papers: list[Paper]) -> Outline:
    return Outline(
        sections=[_section("A"), _section("B")],
        assignments=[
            PaperAssignment(paper_id=p.id, primary_section="A" if i < 2 else "B") for i, p in enumerate(papers)
        ],
        warnings=["note from outline"],
    )


async def _noop_status(event) -> None:
    pass


@pytest.mark.anyio
async def test_pipeline_full_mode_stores_outline_and_its_warnings() -> None:
    builder = AsyncMock(side_effect=lambda q, papers, s: _two_section_outline(papers))
    report = await _pipeline(builder).run("r1", "question", _noop_status)

    assert report.outline is not None and [s.name for s in report.outline.sections] == ["A", "B"]
    assert "note from outline" in report.warnings
    builder.assert_awaited_once()


@pytest.mark.anyio
async def test_pipeline_flat_mode_skips_outline() -> None:
    builder = AsyncMock()
    report = await _pipeline(builder).run("r1", "question", _noop_status, pipeline_mode="flat")

    assert report.outline is None
    builder.assert_not_awaited()


@pytest.mark.anyio
async def test_pipeline_outline_failure_degrades_to_warning() -> None:
    builder = AsyncMock(side_effect=RuntimeError("llm down"))
    report = await _pipeline(builder).run("r1", "question", _noop_status)

    assert report.outline is None
    assert any("Outline generation failed: llm down" in warning for warning in report.warnings)
    assert report.related_work_markdown == "## Related Work"
