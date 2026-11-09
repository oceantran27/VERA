from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.models import (
    CanonicalConcept,
    EntityMention,
    OpenGapCandidate,
    Outline,
    OutlineSection,
    Paper,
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
    order_papers_in_section,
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


def _section(name: str, paper_ids: list[str], notes: dict[str, str] | None = None) -> OutlineSection:
    return OutlineSection(name=name, definition=f"{name} question", paper_ids=paper_ids, paper_notes=notes or {})


def _outline(shared: tuple[str, ...] = (), notes: dict[str, str] | None = None) -> Outline:
    """Sections A (p1, p2) and B (p3, p4); p5 is in no section. Papers in `shared` are also members of B."""
    b_members = [*shared, "p3", "p4"]
    return Outline(
        sections=[_section("A", ["p1", "p2"], notes), _section("B", b_members)],
    )


PAPERS = [_paper(f"p{i}", year=2020 + i) for i in range(1, 6)]
UNITS = [_unit(p.id) for p in PAPERS]


def _plan(evidence="units", relations=None, units=UNITS):
    plan, left_out, unit_int_map = build_section_plan(_outline(), PAPERS, units, [], relations or [], evidence)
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


def test_plan_follows_outline_order_without_a_sentence_cap_and_skips_a_paper_held_by_no_section() -> None:
    plan, left_out, unit_int_map = _plan()

    assert [s["name"] for s in plan] == ["A", "B"]
    assert left_out == []
    section_a = plan[0]
    assert section_a["definition"] == "A question"
    assert [p["label"] for p in section_a["papers"]] == ["R1", "R2"]
    assert all("max_sentences" not in section for section in plan)
    assert section_a["papers"][0]["units"] == [{"id": 1, "role": "METHOD", "text": "p1 says s1.1"}]
    assert "year" not in section_a["papers"][0]
    assert "R5" not in json.dumps(plan)  # p5 is in no section, so the writer is not given it
    assert unit_int_map["1"] == "s1.1"


def test_a_paper_in_two_sections_appears_in_both_and_relations_use_the_members_of_each() -> None:
    outline = _outline(shared=("p1",))
    relations = [PaperRelation("p3", "p4", "alternative", "NER"), PaperRelation("p1", "p3", "same_method", "BERT")]
    plan, _, _ = build_section_plan(outline, PAPERS, UNITS, [], relations, "units")

    assert [p["label"] for p in plan[0]["papers"]] == ["R1", "R2"]
    assert [p["label"] for p in plan[1]["papers"]] == ["R1", "R3", "R4"]
    assert plan[1]["relations"] == [
        {"papers": ["R3", "R4"], "kind": "alternative", "concept": "NER"},
        {"papers": ["R1", "R3"], "kind": "same_method", "concept": "BERT"},
    ]
    assert plan[0]["relations"] == []


def test_paper_notes_reach_the_plan_only_when_asked() -> None:
    outline = _outline(notes={"p1": "adds low-rank matrices"})
    off, _, _ = build_section_plan(outline, PAPERS, UNITS, [], [], "units")
    on, _, _ = build_section_plan(outline, PAPERS, UNITS, [], [], "units", paper_notes=True)

    assert all("note" not in paper for section in off for paper in section["papers"])
    assert on[0]["papers"][0]["note"] == "adds low-rank matrices" and "note" not in on[0]["papers"][1]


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

    assert draft.markdown.index("## A") < draft.markdown.index("## B")
    assert "p1 does X [R1]. p2 does Y [R2]." in draft.markdown
    references = draft.markdown.split("## References", 1)[1]
    assert "- [R1] Title p1 (2021). https://arxiv.org/abs/p1" in references
    assert [s.section for s in draft.sentences] == ["A", "A", "B"]
    assert draft.citation_flags == []
    assert draft.diagnostics["leakage_rate"] == 0.0 and draft.diagnostics["sentences"] == 3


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
    assert any("Leakage: [R3]" in flag and "section 'A'" in flag and "belongs to 'B'" in flag for flag in draft.citation_flags)


def test_a_paper_that_is_a_member_of_two_sections_is_not_leakage_in_either() -> None:
    outline = _outline(shared=("p1",))
    plan = build_section_plan(outline, PAPERS, UNITS, [], [], "units")
    output = _output({"A": [{"text": "p1 [R1].", "unit_ids": [1]}], "B": [{"text": "see also [R1], p3 [R3].", "unit_ids": [1]}]})
    draft = _assemble(output, plan_and_left=plan, outline=outline)

    assert draft.diagnostics["leaked_citations"] == 0


def test_a_citation_of_a_paper_held_by_no_section_is_leakage() -> None:
    draft = _assemble(_output({"A": [{"text": "p1 [R1], and p5 [R5].", "unit_ids": [1]}]}))

    assert draft.diagnostics["leaked_citations"] == 1
    assert any("[R5]" in flag and "belongs to no section" in flag for flag in draft.citation_flags)


def test_no_sentence_is_dropped_whatever_their_number() -> None:
    many = [{"text": f"p3 sentence {i} [R3].", "unit_ids": [1]} for i in range(9)]
    draft = _assemble(_output({"B": many}))

    assert draft.diagnostics["sentences_per_section"]["B"] == 9
    assert "truncated_sentences" not in draft.diagnostics and "secondary_citations" not in draft.diagnostics
    assert not any("cap" in flag for flag in draft.citation_flags)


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

    assert draft.diagnostics["missing_sections"] == ["B"]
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
    assert "unit_ids" in doc and "papers" in doc
    assert "max_sentences" not in doc and "cross_reference_papers" not in doc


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

    async def builder(question, papers, units, settings):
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
        }
    )
    draft = _assemble(output, gaps=[OpenGapCandidate(text="No paper applies X to Y.")])
    report = ResearchReport(
        question="q",
        papers=PAPERS[:4],  # p5 is in no section, so the writer does not cite it
        synthesis=SynthesisOutput(),
        related_work_markdown=draft.markdown,
        references=[
            ReportReference(label=f"R{i}", paper_id=p.id, title=p.title, source=p.source, year=p.year, url=p.url)
            for i, p in enumerate(PAPERS[:4], start=1)
        ],
    )

    scores, parsed = evaluate_structural_integrity(report)

    assert scores.valid_citation_ratio == 1.0 and scores.phantom_citation_rate == 0.0
    assert scores.reference_section_parity is True and scores.bibliography_coverage == 1.0
    cited = [s for s in parsed.sentences if s.citation_labels]
    assert len(cited) == 3
    assert all(not s.text.lstrip().startswith("#") for s in parsed.sentences)
    assert any("No paper applies X to Y" in s.text and not s.citation_labels for s in parsed.sentences)


def test_sectioned_writer_prompt_canonical_sections() -> None:
    from app.services.pipeline import SECTIONED_WRITER_PROMPT, SECTIONED_WRITER_PROMPT_VERSION

    assert SECTIONED_WRITER_PROMPT_VERSION == "v9"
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
    assert "max_sentences" not in SECTIONED_WRITER_PROMPT  # no sentence cap (DEC-ARCH-32)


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


def test_agent_adds_the_notes_rule_and_the_notes_to_the_prompt_only_when_asked(monkeypatch) -> None:
    prompts: list[str] = []
    answer = json.dumps([{"id": 1, "name": "A", "sentences": [{"text": "Paper one is evaluated [R1].", "unit_ids": [1]}]}])

    def fake_llm(settings, prompt):
        prompts.append(prompt)
        return answer

    monkeypatch.setattr("app.services.pipeline.complete_text", fake_llm)
    outline = _outline(notes={"p1": "adds low-rank matrices"})
    for notes in (False, True):
        agent = SectionedWriterAgent()
        agent.predictor = None
        agent("q", outline, PAPERS, UNITS, [], [], paper_notes=notes)

    assert "Paper Notes" not in prompts[0] and "adds low-rank matrices" not in prompts[0]
    assert "Paper Notes" in prompts[1] and "adds low-rank matrices" in prompts[1]
