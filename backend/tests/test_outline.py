from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import (
    GENERAL_CONTEXT_SECTION,
    AssignmentDraft,
    Outline,
    OutlinePlan,
    OutlineSection,
    Paper,
    PaperAssignment,
    PaperGroupDraft,
    PaperGroupingDraft,
    PartitionDraft,
    PartitionGroupDraft,
    RelatedWorkDraft,
    SearchResults,
)
from app.services import outline as outline_module
from app.services.outline import (
    OUTLINE_PARTITION_PROMPT,
    OUTLINE_PLANNER_PROMPT,
    OUTLINE_PROMPT_VERSION,
    PAPER_ASSIGNMENT_PROMPT,
    PARTITION_PROMPT_VERSION,
    _build_assigner_prompt,
    _build_partition_prompt,
    _build_planner_prompt,
    _outline_cache_key,
    _partition_cache_key,
    build_outline,
    build_partition_outline,
    group_papers,
    repair_groups,
    repair_partition,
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
async def test_one_failing_paper_goes_to_general_context_and_the_others_keep_their_sections(tmp_path) -> None:
    good = _assigner()

    def assigner(question, sections, paper) -> AssignmentDraft:
        if paper.id == "p3":
            raise ValueError("Input should be a valid dictionary or instance of AssignmentDraft")
        return good(question, sections, paper)

    outline = await build_outline("q", _papers(), _settings(tmp_path), planner=_planner(), assigner=assigner)

    by_id = {a.paper_id: a for a in outline.assignments}
    assert by_id["p3"].primary_section == GENERAL_CONTEXT_SECTION and by_id["p3"].low_confidence
    assert {pid: by_id[pid].primary_section for pid in TRUTH if pid != "p3"} == {pid: s for pid, s in TRUTH.items() if pid != "p3"}
    assert outline.diagnostics["assignment_failed_count"] == 1
    assert any("p3" in warning and "assignment failed" in warning for warning in outline.warnings)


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


def test_prompts_conform_to_eight_canonical_sections() -> None:
    assert OUTLINE_PROMPT_VERSION == "v7"

    expected_sections = [
        "### 1. ROLE",
        "### 2. TASK",
        "### 3. CONTEXT",
        "### 4. INSTRUCTIONS",
        "### 5. CHAIN OF THOUGHT",
        "### 6. OUTPUT FORMAT",
        "### 7. EXAMPLES",
        "### 8. STOP CONDITION",
    ]
    for header in expected_sections:
        assert header in OUTLINE_PLANNER_PROMPT, f"Missing {header} in OUTLINE_PLANNER_PROMPT"
        assert header in PAPER_ASSIGNMENT_PROMPT, f"Missing {header} in PAPER_ASSIGNMENT_PROMPT"

    # Check placeholders and core operational invariants
    assert "<<QUESTION>>" in OUTLINE_PLANNER_PROMPT
    assert "<<MAX_SECTIONS>>" in OUTLINE_PLANNER_PROMPT
    assert "<<PAPERS>>" in OUTLINE_PLANNER_PROMPT
    assert '"name":' in OUTLINE_PLANNER_PROMPT
    assert "Uniform Conceptual Granularity" in OUTLINE_PLANNER_PROMPT
    assert "Taxonomic Facet Purity" in OUTLINE_PLANNER_PROMPT
    assert "Minimum Cluster Cardinality" in OUTLINE_PLANNER_PROMPT

    assert "<<QUESTION>>" in PAPER_ASSIGNMENT_PROMPT
    assert "<<SECTIONS>>" in PAPER_ASSIGNMENT_PROMPT
    assert "<<PAPER>>" in PAPER_ASSIGNMENT_PROMPT
    assert f'"{GENERAL_CONTEXT_SECTION}"' in PAPER_ASSIGNMENT_PROMPT
    assert "arbitrary order" in PAPER_ASSIGNMENT_PROMPT
    assert '{"primary_section":' in PAPER_ASSIGNMENT_PROMPT
    assert "Core Contribution Matching" in PAPER_ASSIGNMENT_PROMPT
    assert "Conservative Secondary Assignment" in PAPER_ASSIGNMENT_PROMPT

    # Check prompt building helper functions
    papers = _papers(2)
    planner_prompt = _build_planner_prompt("What is X?", papers, 3)
    assert "What is X?" in planner_prompt
    assert "Paper 0" in planner_prompt
    assert "Max sections: 3" in planner_prompt

    sections = [_section("Topic A")]
    assigner_prompt = _build_assigner_prompt("What is X?", sections, papers[0])
    assert "Topic A" in assigner_prompt
    assert "Paper 0" in assigner_prompt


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

    return ResearchPipeline(
        settings=Settings(llm_api_key="test-key"),
        search_agent=FakeSearchAgent(),
        unit_extractor=lambda paper, settings: ([], []),
        writer_agent=MagicMock(return_value=RelatedWorkDraft(markdown="## Related Work")),
        sectioned_writer_agent=MagicMock(return_value=RelatedWorkDraft(markdown="## Related Work")),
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


@pytest.mark.anyio
async def test_pipeline_asks_the_search_agent_for_twenty_papers() -> None:
    seen: list[int] = []
    papers = _papers(4)

    class RecordingSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            seen.append(limit)
            return SearchResults(papers=papers, warnings=[])

    pipeline = _pipeline(AsyncMock(side_effect=lambda q, p, s: _two_section_outline(p)))
    pipeline.search_agent = RecordingSearchAgent()

    await pipeline.run("r1", "question", _noop_status)

    assert seen == [20]


# --- grouping of the "General context" papers ---


def _draft(*groups: tuple[str, list[int]]) -> PaperGroupingDraft:
    return PaperGroupingDraft(groups=[PaperGroupDraft(name=n, definition=f"{n} definition", ids=ids) for n, ids in groups])


def test_repair_keeps_a_valid_partition_and_maps_numbers_to_paper_ids() -> None:
    groups, warnings = repair_groups(_draft(("IR", [1, 2]), ("Memory", [3, 4])), _papers(4))

    assert [(g.name, g.paper_ids) for g in groups] == [("IR", ["p0", "p1"]), ("Memory", ["p2", "p3"])]
    assert warnings == []


def test_repair_handles_the_malformed_answers_seen_on_the_pilot() -> None:
    # O03 pilot: one paper in two groups, and a number that is not in the paper list
    groups, warnings = repair_groups(_draft(("A", [1, 2, 3]), ("B", [3, 4]), ("C", [9, 5])), _papers(5))

    assert [(g.name, g.paper_ids) for g in groups] == [("A", ["p0", "p1", "p2"])]  # B and C fall under two papers
    assert any("two groups" in w for w in warnings) and any("unknown paper number 9" in w for w in warnings)
    assert sum("dissolved" in w for w in warnings) == 2


def test_repair_makes_group_names_unique() -> None:
    groups, _ = repair_groups(_draft(("Same", [1, 2]), ("same", [3, 4])), _papers(4))

    assert [g.name for g in groups] == ["Same", "same (2)"]


def test_grouping_is_skipped_below_four_papers_and_calls_nothing() -> None:
    grouper = MagicMock()

    assert group_papers("q", _papers(3), Settings(llm_api_key="k"), grouper) == ([], [])
    grouper.assert_not_called()


def test_grouping_retries_once_then_falls_back_to_no_groups_with_a_warning() -> None:
    grouper = MagicMock(side_effect=ValueError("bad json"))

    groups, warnings = group_papers("q", _papers(6), Settings(llm_api_key="k"), grouper)

    assert groups == [] and grouper.call_count == 2
    assert len(warnings) == 1 and "bad json" in warnings[0]


# --- global partition outline (DEC-EVAL-21, arm A2) ---
# The papers are the cached real search result of Q04 (the output of the search step); only the LLM answer is a
# hand-written double, as for the planner and assigner above.

REAL_PAPERS_PATH = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "phase2" / "run_cache" / "Q04.json"


def _real_papers() -> list[Paper]:
    return [Paper(**p) for p in json.loads(REAL_PAPERS_PATH.read_text(encoding="utf-8"))["papers"]]


def _group(name: str, ids: list[int], criteria: str = "The paper does X.") -> PartitionGroupDraft:
    return PartitionGroupDraft(name=name, definition=f"{name} scope.", criteria=criteria, ids=ids)


def _partitioner(*groups: PartitionGroupDraft):
    calls: list[int] = []

    def partition(question, papers, max_groups) -> PartitionDraft:
        calls.append(max_groups)
        return PartitionDraft(groups=list(groups))

    partition.calls = calls  # type: ignore[attr-defined]
    return partition


def test_repair_partition_maps_numbers_to_ids_and_repairs_the_malformed_answers() -> None:
    papers = _real_papers()
    draft = PartitionDraft(
        groups=[
            _group("Alpha", [1, 2, 99]),  # 99 is unknown
            _group("Beta", [2, 3, 4], criteria=""),  # 2 is already in Alpha; empty criteria reuses the definition
            _group("Gamma", [5]),  # one paper: dissolved
            _group(GENERAL_CONTEXT_SECTION, [6, 7]),  # reserved name
            _group("alpha", [8, 9]),  # same name as the first group, other case
        ]
    )

    kept, dissolved, warnings = repair_partition(draft, papers)

    by_name = {section.name: ids for section, ids in kept}
    assert by_name["Alpha"] == [papers[0].id, papers[1].id]
    assert by_name["Beta"] == [papers[2].id, papers[3].id]
    assert by_name["Group"] == [papers[5].id, papers[6].id]
    assert by_name["alpha (2)"] == [papers[7].id, papers[8].id]
    assert [s.criteria for s, _ in kept if s.name == "Beta"] == ["Beta scope."]
    assert dissolved == ["Gamma"]
    assert len(warnings) == 4


@pytest.mark.anyio
async def test_partition_outline_sends_unassigned_papers_to_general_context(tmp_path) -> None:
    papers = _real_papers()
    partitioner = _partitioner(_group("Alpha", [1, 2, 3]), _group("Beta", [4, 5]))

    outline = await build_partition_outline("q", papers, _settings(tmp_path), partitioner=partitioner)

    assert partitioner.calls == [len(papers) // 2]
    primary = {a.paper_id: a.primary_section for a in outline.assignments}
    assert [primary[p.id] for p in papers[:5]] == ["Alpha"] * 3 + ["Beta"] * 2
    assert all(primary[p.id] == GENERAL_CONTEXT_SECTION for p in papers[5:])
    assert outline.diagnostics["general_context_rate"] == 0.5
    assert outline.diagnostics["sections_final"] == 2
    assert outline.prompt_version == f"partition-{PARTITION_PROMPT_VERSION}"
    assert all(not a.secondary_sections for a in outline.assignments)


@pytest.mark.anyio
async def test_partition_outline_retries_once_then_raises_when_no_group_is_usable(tmp_path) -> None:
    partitioner = _partitioner(_group("Alone", [1]))

    with pytest.raises(ValueError, match="no group"):
        await build_partition_outline("q", _real_papers(), _settings(tmp_path), partitioner=partitioner)

    assert len(partitioner.calls) == 2


@pytest.mark.anyio
async def test_partition_outline_is_cached_under_its_own_key(tmp_path) -> None:
    papers = _real_papers()
    settings = _settings(tmp_path)
    first = await build_partition_outline("q", papers, settings, partitioner=_partitioner(_group("Alpha", [1, 2])))

    def must_not_run(*args):
        raise AssertionError("cache miss")

    second = await build_partition_outline("q", list(reversed(papers)), settings, partitioner=must_not_run)

    assert second.model_dump() == first.model_dump()
    ids = [p.id for p in papers]
    assert _partition_cache_key("q", "m", ids) != _outline_cache_key("q", "m", ids)


@pytest.mark.anyio
async def test_partition_outline_needs_four_papers(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least"):
        await build_partition_outline("q", _real_papers()[:3], _settings(tmp_path), partitioner=_partitioner())


def test_partition_prompt_has_the_eight_sections_and_fills_its_placeholders() -> None:
    for header in ("### 1. ROLE", "### 2. TASK", "### 3. CONTEXT", "### 4. INSTRUCTIONS", "### 5. CHAIN OF THOUGHT",
                   "### 6. OUTPUT FORMAT", "### 7. EXAMPLES", "### 8. STOP CONDITION", "### INPUT"):
        assert header in OUTLINE_PARTITION_PROMPT
    for placeholder in ("<<QUESTION>>", "<<MAX_GROUPS>>", "<<PAPERS>>"):
        assert placeholder in OUTLINE_PARTITION_PROMPT

    papers = _real_papers()[:2]
    prompt = _build_partition_prompt("What is X?", papers, 5)

    assert "What is X?" in prompt and "Max groups: 5" in prompt and papers[0].title in prompt
    assert "<<" not in prompt.split("### INPUT")[1]


def test_outline_mode_selects_the_builder_and_the_partition_arm_sets_it() -> None:
    import run_benchmark_pipeline as runner

    assert Settings(llm_api_key="k").outline_mode == "sections"
    arm = runner.settings_for_arm(Settings(llm_api_key="k"), "vera-partition")
    assert arm.outline_mode == "partition"
    assert ResearchPipeline(settings=arm).outline_builder is build_partition_outline
    assert ResearchPipeline(settings=Settings(llm_api_key="k")).outline_builder is build_outline


def _assigner_prompt_examples() -> list[tuple[str, dict]]:
    """The worked examples of the assigner prompt: an analysis (which may hold brackets) followed by a JSON list."""
    body = outline_module.PAPER_ASSIGNMENT_PROMPT.split("### 7. EXAMPLES", 1)[1].split("### 8.", 1)[0]
    examples = []
    for chunk in body.split("Example ")[1:]:
        answer = chunk.split("\n", 1)[1].strip()
        examples.append((answer, json.loads(answer.split("JSON:", 1)[1])[0]))
    return examples


def test_an_analysis_with_brackets_before_the_json_is_parsed_from_the_json() -> None:
    from app.llm import parse_json_payload

    examples = _assigner_prompt_examples()
    assert len(examples) == 3 and any("[" in answer.split("JSON:", 1)[0] for answer, _ in examples)
    for answer, expected in examples:
        draft = parse_json_payload(answer, AssignmentDraft)
        assert draft.model_dump() == expected


def test_a_list_of_strings_is_not_an_assignment() -> None:
    with pytest.raises(ValidationError):
        AssignmentDraft.model_validate(["Prompt and Prefix Tuning"])
    assert AssignmentDraft.model_validate([]).primary_section == GENERAL_CONTEXT_SECTION


def test_default_llm_calls_keep_their_raw_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = _assigner_prompt_examples()[1][0]
    monkeypatch.setattr(outline_module, "complete_text", lambda settings, prompt: answer)
    papers = _real_papers()
    sections = [OutlineSection(name="Additive Adapter Modules", definition="d", criteria="c")]
    log: list[dict] = []
    draft = outline_module._llm_assigner(Settings(llm_api_key="k"), log)("Q?", sections, papers[0])
    assert draft.primary_section == "Additive Adapter Modules" and draft.secondary_sections == ["Prompt and Prefix Tuning"]
    assert log == [{"step": "assign", "paper_id": papers[0].id, "raw": answer}]
