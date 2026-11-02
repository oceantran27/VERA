from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.models import (
    GENERAL_CONTEXT_SECTION,
    CanonicalConcept,
    EntityMention,
    OpenGapCandidate,
    Outline,
    OutlineSection,
    Paper,
    PaperAssignment,
    PaperGroup,
    RhetoricalType,
    SearchResults,
    SentenceUnit,
    SynthesisOutput,
    WriterOutputSchema,
)
from app.services import pipeline as pipeline_module
from app.services.concept_graph import ConceptGraphResult
from app.services.hierarchy_resolution import PaperRelation
from app.services.pipeline import (
    SectionedWriterAgent,
    SectionedWriterSignature,
    ResearchPipeline,
    assemble_sectioned_draft,
    build_section_plan,
    fold_general_context,
    order_papers_in_section,
    split_general_context,
)


def _paper(paper_id: str, year: int | None = 2020) -> Paper:
    return Paper(
        id=paper_id, title=f"Title {paper_id}", abstract=f"Abstract {paper_id}", source="arxiv", year=year,
        url=f"https://arxiv.org/abs/{paper_id}",
    )


def _unit(paper_id: str, unit_id: str = "s1.1", mentions: list[EntityMention] | None = None) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id, paper_id=paper_id, sentence_id=1, parent_start=0, parent_end=5,
        text=f"{paper_id} says {unit_id}", role=RhetoricalType.METHOD, mentions=mentions or [],
    )


def _section(name: str) -> OutlineSection:
    return OutlineSection(name=name, definition=f"{name} def", criteria=f"{name} crit")


def _outline(secondary: dict[str, list[str]] | None = None) -> Outline:
    secondary = secondary or {}
    assignments = [
        PaperAssignment(paper_id="p1", primary_section="A", secondary_sections=secondary.get("p1", [])),
        PaperAssignment(paper_id="p2", primary_section="A"),
        PaperAssignment(paper_id="p3", primary_section="B"),
        PaperAssignment(paper_id="p4", primary_section="B"),
        PaperAssignment(paper_id="p5", primary_section=GENERAL_CONTEXT_SECTION),
    ]
    return Outline(sections=[_section("A"), _section("B")], assignments=assignments)


PAPERS = [_paper(f"p{i}", year=2020 + i) for i in range(1, 6)]
UNITS = [_unit(p.id) for p in PAPERS]


def _plan(evidence="units", relations=None, units=UNITS, sentences_per_paper=2):
    plan, left_out, unit_int_map = build_section_plan(_outline(), PAPERS, units, [], relations or [], evidence, sentences_per_paper)
    return plan, left_out, unit_int_map


def _output(sections: dict[str, list[dict]]) -> WriterOutputSchema:
    return WriterOutputSchema.model_validate(
        {"sections": [{"name": name, "sentences": sentences} for name, sentences in sections.items()]}
    )


def _good_output() -> WriterOutputSchema:
    return _output(
        {
            "A": [
                {"text": "p1 does X [R1].", "unit_ids": [1]},
                {"text": "p2 does Y [R2].", "unit_ids": [1]},
            ],
            "B": [{"text": "p3 and p4 differ [R3][R4].", "unit_ids": [1]}],
            GENERAL_CONTEXT_SECTION: [{"text": "p5 is background [R5].", "unit_ids": [1]}],
        }
    )


def _assemble(output, plan_and_left=None, gaps=None, evidence="units", outline=None, units=UNITS):
    if plan_and_left is not None:
        if len(plan_and_left) == 3:
            plan, left_out, unit_int_map = plan_and_left
        else:
            plan, left_out = plan_and_left
            unit_int_map = None
    else:
        plan, left_out, unit_int_map = _plan(evidence=evidence, units=units)
    return assemble_sectioned_draft(
        plan, output, outline or _outline(), PAPERS, units, gaps or [], evidence, left_out, unit_int_map
    )


# --- ordering and plan ---


def test_papers_are_ordered_by_year_then_method_position_then_id() -> None:
    papers = {
        "a": _paper("a", 2021), "b": _paper("b", 2021), "c": _paper("c", 2019), "d": _paper("d", None),
        "e": _paper("e", 2021),
    }
    concepts = [
        CanonicalConcept(concept_id="root", definition="root"),
        CanonicalConcept(concept_id="child", definition="child", parent_concept_ids=["root"]),
    ]
    method = lambda cid: [EntityMention(text="m", entity_type="Method", span=(0, 1), concept_id=cid)]
    units = [_unit("a", mentions=method("child")), _unit("b", mentions=method("root"))]

    ordered = order_papers_in_section(["a", "b", "c", "d", "e"], papers, units, concepts)

    # 2019 first; in 2021 the paper on the parent concept (b) before the child (a); no Method concept (e) last;
    # the paper without a year at the very end
    assert ordered == ["c", "b", "a", "e", "d"]


def test_plan_follows_outline_order_with_general_context_last_and_caps() -> None:
    plan, left_out, unit_int_map = _plan()

    assert [s["name"] for s in plan] == ["A", "B", GENERAL_CONTEXT_SECTION]
    assert left_out == []
    section_a = plan[0]
    assert [p["label"] for p in section_a["papers"]] == ["R1", "R2"]
    assert section_a["max_sentences"] == 4 and plan[2]["max_sentences"] == 2
    assert section_a["papers"][0]["units"] == [{"id": 1, "role": "METHOD", "text": "p1 says s1.1"}]
    assert "cross_reference_papers" not in section_a
    assert "year" not in section_a["papers"][0]
    assert "general_context" not in plan[2]
    assert "Foundational background" in plan[2]["definition"]
    assert unit_int_map["1"] == "s1.1"


def test_plan_lists_secondary_papers_as_cross_references_and_grid_relations() -> None:
    outline = _outline(secondary={"p1": ["B"]})
    relations = [PaperRelation("p3", "p4", "alternative", "NER"), PaperRelation("p1", "p3", "same_method", "BERT")]
    plan, _, _ = build_section_plan(outline, PAPERS, UNITS, [], relations, "units", 2)

    section_b = plan[1]
    # cross_reference_papers is removed from plan for prompt simplicity
    assert "cross_reference_papers" not in section_b
    # only relations between two primary papers of the section are given
    assert section_b["relations"] == [{"papers": ["R3", "R4"], "kind": "alternative", "concept": "NER"}]


def test_abstract_evidence_has_no_units_and_no_relations() -> None:
    relations = [PaperRelation("p3", "p4", "alternative", "NER")]
    plan, left_out, _ = _plan(evidence="abstracts", relations=relations)

    assert left_out == []
    assert "units" not in plan[0]["papers"][0] and plan[0]["papers"][0]["abstract"] == "Abstract p1"
    assert all(section["relations"] == [] for section in plan)


def test_paper_without_units_is_left_out_of_the_plan() -> None:
    units = [u for u in UNITS if u.paper_id != "p2"]
    plan, left_out, _ = _plan(units=units)

    assert left_out == ["p2"]
    assert [p["label"] for p in plan[0]["papers"]] == ["R1"]


# --- assembling the draft ---


def test_assembly_builds_markdown_sidecar_and_references() -> None:
    draft = _assemble(_good_output())

    assert draft.markdown.index("## A") < draft.markdown.index("## B") < draft.markdown.index(f"## {GENERAL_CONTEXT_SECTION}")
    assert "p1 does X [R1]. p2 does Y [R2]." in draft.markdown
    references = draft.markdown.split("## References", 1)[1]
    assert "- [R1] Title p1 (2021). https://arxiv.org/abs/p1" in references
    assert [s.section for s in draft.sentences] == ["A", "A", "B", GENERAL_CONTEXT_SECTION]
    assert draft.citation_flags == []
    assert draft.diagnostics["leakage_rate"] == 0.0 and draft.diagnostics["sentences"] == 4


def test_gap_sentences_are_appended_verbatim_without_labels() -> None:
    gaps = [OpenGapCandidate(text="No paper applies X to Y.")]
    draft = _assemble(_good_output(), gaps=gaps)

    body = draft.markdown.split("## References", 1)[0]
    assert "## Research gaps\n\nNo paper applies X to Y." in body
    assert "[R" not in body.split("## Research gaps", 1)[1]


def test_leakage_is_counted_and_flagged() -> None:
    output = _output(
        {
            "A": [{"text": "p1 [R1] and a stray one [R3].", "unit_ids": [1]}],
            "B": [{"text": "p3 [R3].", "unit_ids": [1]}, {"text": "p4 [R4].", "unit_ids": [1]}],
        }
    )
    draft = _assemble(output)

    assert draft.diagnostics["leaked_citations"] == 1
    assert draft.diagnostics["citations"] == 4
    assert draft.diagnostics["leakage_rate"] == pytest.approx(0.25)
    assert any("Leakage: [R3]" in flag and "section 'A'" in flag for flag in draft.citation_flags)


def test_secondary_section_citation_is_not_leakage() -> None:
    outline = _outline(secondary={"p1": ["B"]})
    plan = build_section_plan(outline, PAPERS, UNITS, [], [], "units", 2)
    output = _output({"B": [{"text": "see also [R1].", "unit_ids": [1]}, {"text": "p3 [R3] p4 [R4].", "unit_ids": []}]})
    draft = _assemble(output, plan_and_left=plan, outline=outline)

    assert draft.diagnostics["leaked_citations"] == 0 and draft.diagnostics["secondary_citations"] == 1


def test_sentences_over_the_cap_are_truncated_and_counted() -> None:
    many = [{"text": f"p3 sentence {i} [R3].", "unit_ids": [1]} for i in range(6)]
    draft = _assemble(_output({"B": many}))  # B has 2 papers -> cap 4

    assert draft.diagnostics["sentences_per_section"]["B"] == 4
    assert draft.diagnostics["truncated_sentences"] == 2
    assert any("over its cap of 4" in flag for flag in draft.citation_flags)


def test_unit_id_of_another_paper_is_flagged_and_missing_units_counted() -> None:
    units = [_unit("p1", "s1.1"), _unit("p2", "s1.1"), _unit("p3", "s9.9"), _unit("p4", "s1.1"), _unit("p5", "s1.1")]
    output = _output(
        {
            "A": [{"text": "p1 [R1].", "unit_ids": ["s9.9"]}, {"text": "p2 [R2].", "unit_ids": []}],
            "B": [{"text": "p3 [R3].", "unit_ids": ["s9.9"]}],
        }
    )
    draft = _assemble(output, units=units)

    assert any("unit id 's9.9'" in flag for flag in draft.citation_flags)
    assert sum("unit id" in flag for flag in draft.citation_flags) == 1  # p3 really owns s9.9
    assert draft.diagnostics["sentences_without_units"] == 1


def test_missing_and_unknown_sections_are_reported() -> None:
    draft = _assemble(_output({"A": [{"text": "p1 [R1].", "unit_ids": []}], "Nope": [{"text": "x", "unit_ids": []}]}))

    assert draft.diagnostics["missing_sections"] == ["B", GENERAL_CONTEXT_SECTION]
    assert any("unknown section 'Nope'" in flag for flag in draft.citation_flags)


def test_untraceable_label_is_flagged() -> None:
    draft = _assemble(_output({"A": [{"text": "ghost [R9].", "unit_ids": []}]}))

    assert any("[R9] does not trace" in flag for flag in draft.citation_flags)


# --- the agent ---


def _agent(answers: list[str]) -> SectionedWriterAgent:
    agent = SectionedWriterAgent()
    agent.predictor = MagicMock(side_effect=[SimpleNamespace(sections_output=a) for a in answers])
    return agent


def _call(agent: SectionedWriterAgent, evidence="units"):
    return agent("question", _outline(), PAPERS, UNITS, [], [], evidence=evidence)


def test_agent_retries_once_on_invalid_json_then_assembles() -> None:
    good = json.dumps({"sections": [{"name": "A", "sentences": [{"text": "p1 [R1].", "unit_ids": [1]}]}]})
    agent = _agent(["not json", good])

    draft = _call(agent)

    assert agent.predictor.call_count == 2
    assert "## A" in draft.markdown and draft.sentences[0].unit_ids == ["s1.1"]


def test_agent_raises_after_two_unusable_answers() -> None:
    agent = _agent(["nope", "{still not valid"])

    with pytest.raises(ValueError, match="unusable JSON 2 times"):
        _call(agent)


def test_abstract_evidence_payload_has_no_unit_text() -> None:
    good = json.dumps({"sections": []})
    agent = _agent([good])

    _call(agent, evidence="abstracts")

    sections = json.loads(agent.predictor.call_args.kwargs["sections_json"])
    assert "units" not in sections[0]["papers"][0] and "abstract" in sections[0]["papers"][0]


def test_signature_prompt_states_the_section_rules() -> None:
    doc = SectionedWriterSignature.__doc__
    assert "cross_reference_papers" in doc and "unit_ids" in doc and "max_sentences" in doc


# --- pipeline stage ---


async def _noop_status(event) -> None:
    pass


def _pipeline(sectioned_writer, flat_writer, outline: Outline | None, monkeypatch) -> ResearchPipeline:
    class FakeSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            return SearchResults(papers=PAPERS, warnings=[])

    class FakeStore:
        async def store_papers(self, *a, **k) -> None:
            pass

        async def store_report(self, *a, **k) -> None:
            pass

    async def builder(question, papers, settings):
        if outline is None:
            raise RuntimeError("no outline")
        return outline

    monkeypatch.setattr(
        pipeline_module,
        "build_concept_graph",
        lambda ubp, settings, llm=None: ConceptGraphResult(units=[u for items in ubp.values() for u in items]),
    )
    return ResearchPipeline(
        settings=Settings(llm_api_key="test-key"),
        search_agent=FakeSearchAgent(),
        unit_extractor=lambda paper, settings: ([_unit(paper.id)], []),
        outline_builder=builder,
        writer_agent=flat_writer,
        sectioned_writer_agent=sectioned_writer,
        artifact_store=FakeStore(),
    )


@pytest.mark.anyio
async def test_pipeline_uses_the_sectioned_writer_and_stores_the_sidecar(monkeypatch) -> None:
    good = json.dumps({"sections": [{"name": "A", "sentences": [{"text": "p1 [R1].", "unit_ids": [1]}]}]})
    sectioned = _agent([good])
    flat = MagicMock()
    report = await _pipeline(sectioned, flat, _outline(), monkeypatch).run("r1", "question", _noop_status)

    flat.assert_not_called()
    assert "## A" in report.related_work_markdown
    assert [s.section for s in report.writer_trace] == ["A"]
    assert report.writer_diagnostics["evidence"] == "units"


@pytest.mark.anyio
async def test_pipeline_falls_back_to_the_flat_writer_with_a_warning(monkeypatch) -> None:
    from app.models import RelatedWorkDraft

    sectioned = _agent(["bad", "worse"])
    flat = MagicMock(return_value=RelatedWorkDraft(markdown="## Flat"))
    report = await _pipeline(sectioned, flat, _outline(), monkeypatch).run("r1", "question", _noop_status)

    assert report.related_work_markdown == "## Flat"
    assert any(w.startswith("Sectioned writer failed, using the flat writer") for w in report.warnings)
    assert report.writer_trace == []


@pytest.mark.anyio
async def test_pipeline_without_an_outline_uses_the_flat_writer(monkeypatch) -> None:
    from app.models import RelatedWorkDraft

    sectioned = _agent([])
    flat = MagicMock(return_value=RelatedWorkDraft(markdown="## Flat"))
    report = await _pipeline(sectioned, flat, None, monkeypatch).run("r1", "question", _noop_status)

    assert report.related_work_markdown == "## Flat"
    sectioned.predictor.assert_not_called()


def test_sectioned_draft_is_scored_cleanly_by_the_evaluation_harness() -> None:
    """Headings and the uncited gap paragraph must not become cited sentences; References parity must hold."""
    from app.evaluation.integrity_checker import evaluate_structural_integrity
    from app.models import ReportReference, ResearchReport

    output = _output(  # sentences start with a capital letter, as written prose does: the harness splitter needs it
        {
            "A": [{"text": "Paper one does X [R1].", "unit_ids": [1]}, {"text": "Paper two does Y [R2].", "unit_ids": [1]}],
            "B": [{"text": "Papers three and four differ [R3][R4].", "unit_ids": [1]}],
            GENERAL_CONTEXT_SECTION: [{"text": "Paper five is background [R5].", "unit_ids": [1]}],
        }
    )
    draft = _assemble(output, gaps=[OpenGapCandidate(text="No paper applies X to Y.")])
    report = ResearchReport(
        question="q",
        papers=PAPERS,
        synthesis=SynthesisOutput(),
        related_work_markdown=draft.markdown,
        references=[
            ReportReference(label=f"R{i}", paper_id=p.id, title=p.title, source=p.source, year=p.year, url=p.url)
            for i, p in enumerate(PAPERS, start=1)
        ],
    )

    scores, parsed = evaluate_structural_integrity(report)

    assert scores.valid_citation_ratio == 1.0 and scores.phantom_citation_rate == 0.0
    assert scores.reference_section_parity is True and scores.bibliography_coverage == 1.0
    cited = [s for s in parsed.sentences if s.citation_labels]
    assert len(cited) == 4
    assert all(not s.text.lstrip().startswith("#") for s in parsed.sentences)
    assert any("No paper applies X to Y" in s.text and not s.citation_labels for s in parsed.sentences)


def test_sectioned_writer_prompt_canonical_sections() -> None:
    from app.services.pipeline import SECTIONED_WRITER_PROMPT, SECTIONED_WRITER_PROMPT_VERSION

    assert SECTIONED_WRITER_PROMPT_VERSION == "v8"
    for section in [
        "### ROLE",
        "### TASK",
        "### CONTEXT",
        "### INSTRUCTIONS",
        "### REASONING PROCESS",
        "### OUTPUT FORMAT",
        "### EXAMPLES",
        "### STOP CONDITION",
        "### INPUT",
    ]:
        assert section in SECTIONED_WRITER_PROMPT, f"Missing section {section}"

    assert "VERA" not in SECTIONED_WRITER_PROMPT
    assert "Downstream" not in SECTIONED_WRITER_PROMPT


def test_sectioned_writer_plain_prompt_json_list_success(monkeypatch) -> None:
    from app.services.pipeline import SectionedWriterAgent

    agent = SectionedWriterAgent()
    # Ensure predictor is not a mock so forward runs plain prompt complete_text path
    agent.predictor = None

    mock_llm_response = """[
        {
            "id": 1,
            "name": "A",
            "sentences": [
                {"text": "Paper one evaluates the proposed technique [R1].", "unit_ids": [1]},
                {"text": "Paper two extends this paradigm [R2].", "unit_ids": [1]}
            ]
        },
        {
            "id": 2,
            "name": "B",
            "sentences": [
                {"text": "Papers three and four represent alternative formulations [R3] [R4].", "unit_ids": [1]}
            ]
        }
    ]"""

    monkeypatch.setattr("app.services.pipeline.complete_text", lambda settings, prompt: mock_llm_response)

    draft = agent("question", _outline(), PAPERS, UNITS, [], [])
    assert "## A" in draft.markdown
    assert "## B" in draft.markdown
    assert len(draft.sentences) == 3
    assert draft.diagnostics["citations"] == 4


# --- grouped "General context" ---


def _grouped_outline() -> Outline:
    assignments = [
        PaperAssignment(paper_id="p1", primary_section="A"),
        PaperAssignment(paper_id="p2", primary_section="A"),
        PaperAssignment(paper_id="p3", primary_section=GENERAL_CONTEXT_SECTION),
        PaperAssignment(paper_id="p4", primary_section=GENERAL_CONTEXT_SECTION),
        PaperAssignment(paper_id="p5", primary_section=GENERAL_CONTEXT_SECTION),
    ]
    return Outline(sections=[_section("A")], assignments=assignments)


GROUPS = [PaperGroup(name="Retrieval", definition="uses retrieval", paper_ids=["p3", "p4"])]


def _grouped_plan():
    plan, _, unit_int_map = build_section_plan(_grouped_outline(), PAPERS, UNITS, [], [], "units", 2)
    return plan, unit_int_map


def test_split_replaces_general_context_by_group_sections_and_an_other_works_section() -> None:
    plan, _ = _grouped_plan()

    writer_plan = split_general_context(plan, GROUPS, PAPERS)

    assert [s["name"] for s in writer_plan] == ["A", "General context: Retrieval", "General context: other works"]
    assert [s["id"] for s in writer_plan] == [1, 2, 3]
    assert writer_plan[1]["max_sentences"] == 1 and [p["label"] for p in writer_plan[1]["papers"]] == ["R3", "R4"]
    assert [p["label"] for p in writer_plan[2]["papers"]] == ["R5"] and writer_plan[2]["max_sentences"] == 1
    assert writer_plan[1]["papers"][0]["units"] == plan[1]["papers"][0]["units"]  # unit numbers are reused


def test_split_without_a_usable_group_returns_the_plan_unchanged() -> None:
    plan, _ = _grouped_plan()

    assert split_general_context(plan, [], PAPERS) is plan
    assert split_general_context(plan, [PaperGroup(name="x", definition="x", paper_ids=["p3", "zzz"])], PAPERS) is plan


def test_fold_merges_group_sentences_into_general_context_and_flags_group_leakage() -> None:
    plan, _ = _grouped_plan()
    writer_plan = split_general_context(plan, GROUPS, PAPERS)
    output = _output(
        {
            "A": [{"text": "p1 and p2 [R1][R2].", "unit_ids": [1]}],
            "General context: Retrieval": [{"text": "p3 and p4 retrieve [R3][R5].", "unit_ids": [3, 4]}],
            "General context: other works": [{"text": "p5 stands alone [R5].", "unit_ids": [5]}],
        }
    )

    folded, flags = fold_general_context(output, writer_plan)

    assert [s.name for s in folded.sections] == ["A", GENERAL_CONTEXT_SECTION]
    assert [s.text for s in folded.sections[1].sentences] == ["p3 and p4 retrieve [R3][R5].", "p5 stands alone [R5]."]
    assert flags == ["Group leakage: ['R5'] cited in 'General context: Retrieval' but not in that group."]


def test_agent_with_groups_writes_one_general_context_paragraph_and_records_the_groups(monkeypatch) -> None:
    agent = SectionedWriterAgent()
    agent.predictor = None
    prompts: list[str] = []

    def fake_llm(settings, prompt):
        prompts.append(prompt)
        return json.dumps(
            [
                {"id": 1, "name": "A", "sentences": [{"text": "p1 and p2 agree [R1][R2].", "unit_ids": [1]}]},
                {"id": 2, "name": "General context: Retrieval", "sentences": [{"text": "p3 and p4 retrieve [R3][R4].", "unit_ids": [3]}]},
                {"id": 3, "name": "General context: other works", "sentences": [{"text": "p5 is apart [R5].", "unit_ids": [5]}]},
            ]
        )

    monkeypatch.setattr("app.services.pipeline.complete_text", fake_llm)

    draft = agent("q", _grouped_outline(), PAPERS, UNITS, [], [], general_groups=GROUPS)

    assert draft.markdown.count("## General context") == 1
    assert "General context: Retrieval" in prompts[0] and "Grouped sections" in prompts[0]
    assert draft.diagnostics["general_groups"] == [{"name": "Retrieval", "paper_ids": ["p3", "p4"]}]
    assert draft.diagnostics["leaked_citations"] == 0 and draft.diagnostics["group_leaked_citations"] == 0
