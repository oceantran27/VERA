from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from app.models import (
    BACKGROUND_SECTION_DEFINITION,
    BACKGROUND_SECTION_NAME,
    Outline,
    OutlineDraft,
    OutlinePaperDraft,
    OutlineParagraphDraft,
    OutlineSection,
    Paper,
    RelatedWorkDraft,
    SearchResults,
    SentenceUnit,
)
from app.services.outline import (
    EXCLUDED_ROLES,
    OUTLINE_ATTEMPTS,
    OUTLINE_PROMPT,
    OUTLINE_PROMPT_VERSION,
    OutlineCoverageError,
    background_empty,
    missing_numbers,
    _build_prompt,
    build_outline,
    repair_outline,
    _outline_cache_key,
    build_paper_cards,
)
from app.services.pipeline import ResearchPipeline

# The papers and sentence units are the real output of the extraction steps (P0c-P2) on the 20 papers of the hand-read
# (app/evaluation/data/handread); only the outline answer is missing, so the tests of the answer check and the repair
# are written from the answers of the first real run (plan.md, DEC-ARCH-32).
HANDREAD = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "handread"


def _real_papers_and_units(question_id: Optional[str] = "Q04") -> tuple[list[Paper], list[SentenceUnit]]:
    """The real papers and units of one hand-read question (two papers), or of all twenty when `question_id` is None."""
    fields = set(Paper.model_fields)
    raw_papers = [
        p for p in json.loads((HANDREAD / "papers.json").read_text(encoding="utf-8"))
        if question_id is None or p["question_id"] == question_id
    ]
    papers = [Paper(**{k: v for k, v in raw.items() if k in fields}) for raw in raw_papers]
    wanted = {paper.id for paper in papers}
    units = [
        SentenceUnit(**unit)
        for entry in json.loads((HANDREAD / "units.json").read_text(encoding="utf-8"))
        if entry["paper_id"] in wanted
        for unit in entry["units"]
    ]
    return papers, units


# --- the outline input ---


def test_cards_are_numbered_in_paper_order_and_cut_from_the_original_abstract() -> None:
    papers, units = _real_papers_and_units()
    cards = build_paper_cards(papers, units)

    assert [card["id"] for card in cards] == list(range(1, len(papers) + 1))
    assert [card["title"] for card in cards] == [paper.title for paper in papers]
    spans = {(u.paper_id, u.sentence_id): (u.parent_start, u.parent_end) for u in units}
    for paper, card in zip(papers, cards):
        original = {paper.abstract[start:end].strip() for (paper_id, _), (start, end) in spans.items() if paper_id == paper.id}
        assert card["sentences"] and set(card["sentences"]) <= original  # nothing rewritten, nothing invented


def test_a_sentence_is_dropped_only_when_every_unit_of_it_is_background_or_other() -> None:
    papers, units = _real_papers_and_units()
    cards = build_paper_cards(papers, units)

    dropped_any = False
    for paper, card in zip(papers, cards):
        by_sentence: dict[int, list[SentenceUnit]] = {}
        for unit in units:
            if unit.paper_id == paper.id:
                by_sentence.setdefault(unit.sentence_id, []).append(unit)
        for sentence_id, group in by_sentence.items():
            text = paper.abstract[group[0].parent_start : group[0].parent_end].strip()
            if all(unit.role in EXCLUDED_ROLES for unit in group):
                dropped_any = True
                assert text not in card["sentences"]
            else:
                assert text in card["sentences"]
        order = [paper.abstract.index(text) for text in card["sentences"]]
        assert order == sorted(order)  # abstract order
    assert dropped_any  # the real data holds background sentences, so the filter is exercised


def test_a_paper_without_units_is_judged_from_its_title_alone() -> None:
    papers, _ = _real_papers_and_units()
    cards = build_paper_cards(papers, [])

    assert all(card["sentences"] == [] for card in cards)
    assert [card["title"] for card in cards] == [paper.title for paper in papers]


def test_a_unit_without_a_role_is_kept() -> None:
    papers, units = _real_papers_and_units()
    target = papers[0]
    blank = [unit.model_copy(update={"role": None}) if unit.paper_id == target.id else unit for unit in units]
    cards = build_paper_cards(papers, blank)

    sentence_ids = {unit.sentence_id for unit in units if unit.paper_id == target.id}
    assert len(cards[0]["sentences"]) == len(sentence_ids)


# --- the prompt ---


def test_prompt_conforms_to_eight_canonical_sections_and_fills_its_placeholders() -> None:
    assert OUTLINE_PROMPT_VERSION == "v14"
    assert "exactly one entry for each id from 1 to N" in OUTLINE_PROMPT
    for header in [
        "### 1. ROLE",
        "### 2. TASK",
        "### 3. CONTEXT",
        "### 4. INSTRUCTIONS",
        "### 5. CHAIN OF THOUGHT",
        "### 6. OUTPUT FORMAT",
        "### 7. EXAMPLES",
        "### 8. STOP CONDITION",
    ]:
        assert header in OUTLINE_PROMPT, f"missing {header}"
    for placeholder in ("<<QUESTION>>", "<<MAX_PARAGRAPHS>>", "<<PAPERS>>"):
        assert placeholder in OUTLINE_PROMPT

    papers, units = _real_papers_and_units()
    cards = build_paper_cards(papers, units)
    prompt = _build_prompt("What is X?", cards, len(papers) // 2)
    assert "<<" not in prompt and "### CORRECTION" not in prompt
    assert BACKGROUND_SECTION_DEFINITION in prompt
    assert _build_prompt("What is X?", cards, 2, "### CORRECTION\nmore").endswith("### CORRECTION\nmore\n")
    assert "Question: What is X?" in prompt and f"Max paragraphs: {len(papers) // 2}" in prompt
    assert papers[0].title in prompt and cards[0]["sentences"][0] in prompt


# --- coverage: every paper in at least one paragraph (DEC-ARCH-32) ---
# The papers and units are the real ones; the answers are scripted to exercise the ask-again logic only. Tests of the
# repair on the answers of a real run follow once the first real runs are saved.


def _draft(names: list[str], assignments: dict[int, list[int]]) -> OutlineDraft:
    """The body paragraphs `names` (numbered from 2: paragraph 1 is the fixed Background) and, per paper number, the
    paragraph numbers it belongs to."""
    return OutlineDraft(
        paragraphs=[OutlineParagraphDraft(name=name, question=f"{name}?") for name in names],
        papers=[OutlinePaperDraft(id=i, paragraphs=numbers, note=f"note {i}") for i, numbers in assignments.items()],
    )


def _scripted(answers: list[OutlineDraft]):
    seen: list[Optional[str]] = []

    def drafter(question, cards, max_paragraphs, correction=None):
        seen.append(correction)
        return answers[len(seen) - 1]

    return drafter, seen


def _build(papers, units, drafter):
    return asyncio.run(build_outline("q", papers, units, Settings(llm_api_key="k", outline_cache_path=None), drafter))


def _complete(everyone: list[int]) -> dict[int, list[int]]:
    """Paper 1 in the Background, paper 3 in both body paragraphs, the others split between the two."""
    return {i: [1] if i == 1 else ([2, 3] if i == 3 else [2 if i < 3 else 3]) for i in everyone}


def test_a_complete_first_answer_needs_one_call_and_puts_the_background_first() -> None:
    papers, units = _real_papers_and_units(None)
    everyone = list(range(1, len(papers) + 1))
    drafter, seen = _scripted([_draft(["A", "B"], _complete(everyone))])

    outline = _build(papers, units, drafter)

    assert seen == [None]
    assert [s.name for s in outline.sections] == [BACKGROUND_SECTION_NAME, "A", "B"]
    assert outline.sections[0].definition == BACKGROUND_SECTION_DEFINITION
    assert outline.sections[0].paper_ids == [papers[0].id]
    assert {pid for s in outline.sections for pid in s.paper_ids} == {p.id for p in papers}
    assert outline.diagnostics["first_answer_missing_count"] == 0 and outline.diagnostics["attempts"] == 1
    assert outline.diagnostics["background_size"] == 1 and outline.diagnostics["first_answer_background_empty"] is False
    assert outline.diagnostics["background_only_papers"] == [papers[0].id]


def test_papers_left_out_are_asked_again_with_the_previous_answer_and_the_missing_numbers() -> None:
    papers, units = _real_papers_and_units(None)
    everyone = list(range(1, len(papers) + 1))
    first = _draft(["First"], {i: [1] if i == 1 else [2] for i in everyone[:-2]})
    drafter, seen = _scripted([first, _draft(["First", "Last"], {i: [1] if i == 1 else ([2] if i < everyone[-1] - 1 else [3]) for i in everyone})])

    outline = _build(papers, units, drafter)

    last_two = f"{everyone[-2]}, {everyone[-1]}"
    assert seen[0] is None and "### CORRECTION" in seen[1] and last_two in seen[1] and '"First"' in seen[1]
    assert {pid for s in outline.sections for pid in s.paper_ids} == {p.id for p in papers}
    assert outline.diagnostics["first_answer_missing_count"] == 2 and outline.diagnostics["attempts"] == 2
    assert any("first left 2 paper(s) out" in w for w in outline.warnings)


def test_papers_still_left_out_after_every_ask_raise_a_coverage_error() -> None:
    papers, units = _real_papers_and_units(None)
    everyone = list(range(1, len(papers) + 1))
    drafter, seen = _scripted([_draft(["First"], {i: [1] if i == 1 else [2] for i in everyone[:-1]})] * OUTLINE_ATTEMPTS)

    with pytest.raises(OutlineCoverageError, match=str(everyone[-1])):
        _build(papers, units, drafter)
    assert len(seen) == OUTLINE_ATTEMPTS


def test_an_empty_background_is_asked_again_and_the_correction_names_paragraph_one() -> None:
    papers, units = _real_papers_and_units(None)
    everyone = list(range(1, len(papers) + 1))
    no_background = _draft(["A"], {i: [2] for i in everyone})
    drafter, seen = _scripted([no_background, _draft(["A"], {i: [1, 2] if i == 1 else [2] for i in everyone})])

    outline = _build(papers, units, drafter)

    assert "paragraph 1 (Background)" in seen[1] and "### CORRECTION" in seen[1]
    assert outline.sections[0].name == BACKGROUND_SECTION_NAME
    assert outline.diagnostics["first_answer_background_empty"] is True and outline.diagnostics["attempts"] == 2


def test_an_empty_background_after_every_ask_raises_a_coverage_error() -> None:
    papers, units = _real_papers_and_units(None)
    everyone = list(range(1, len(papers) + 1))
    drafter, seen = _scripted([_draft(["A"], {i: [2] for i in everyone})] * OUTLINE_ATTEMPTS)

    with pytest.raises(OutlineCoverageError, match="Background"):
        _build(papers, units, drafter)
    assert len(seen) == OUTLINE_ATTEMPTS


def test_the_background_does_not_count_toward_the_bound_and_may_hold_papers_only_there() -> None:
    papers, units = _real_papers_and_units(None)
    n = len(papers)
    everyone = list(range(1, n + 1))
    names = [f"P{k}" for k in range(1, n // 2 + 1)]  # exactly the bound of body paragraphs
    assignments = {i: [1] if i <= 2 else [2 + (i - 3) % len(names)] for i in everyone}
    drafter, _ = _scripted([_draft(names, assignments)])

    outline = _build(papers, units, drafter)

    assert len(outline.sections) == len(names) + 1  # the body paragraphs plus the Background
    assert outline.diagnostics["background_only_papers"] == [papers[0].id, papers[1].id]


def test_repair_builds_the_background_first_and_the_other_sections_in_search_rank_order() -> None:
    papers, _ = _real_papers_and_units(None)
    draft = _draft(["A", "B"], {3: [3], 1: [2, 3], 2: [2], 4: [1]})

    sections, dissolved, warnings = repair_outline(draft, papers)

    assert [s.name for s in sections] == [BACKGROUND_SECTION_NAME, "A", "B"] and dissolved == [] and warnings == []
    assert sections[0].paper_ids == [papers[3].id]
    assert sections[1].paper_ids == [papers[0].id, papers[1].id]  # rank order, not the order of the answer
    assert sections[2].paper_ids == [papers[0].id, papers[2].id]
    assert sections[1].paper_notes[papers[0].id] == sections[2].paper_notes[papers[0].id] == "note 1"
    assert not background_empty(sections)


def test_repair_drops_unknown_numbers_merges_repeated_papers_and_dissolves_empty_paragraphs() -> None:
    papers, _ = _real_papers_and_units(None)
    n = len(papers)
    draft = _draft(["A", "B", "C"], {1: [2, 10], n + 5: [2], 2: [2]})
    draft.papers.append(OutlinePaperDraft(id=2, paragraphs=[3], note="again"))

    sections, dissolved, warnings = repair_outline(draft, papers)

    assert [s.name for s in sections] == ["A", "B"] and dissolved == ["C"]
    assert sections[1].paper_ids == [papers[1].id]
    assert sections[0].paper_notes[papers[1].id] == "note 2"  # the first note of a paper is kept
    assert any("unknown paper number" in w for w in warnings)
    assert any("paragraph number 10" in w for w in warnings)
    assert any("listed twice" in w for w in warnings)
    assert any("dissolved" in w for w in warnings)
    assert background_empty(sections)


def test_a_paper_stranded_by_a_dissolved_paragraph_counts_as_missing() -> None:
    papers, _ = _real_papers_and_units(None)
    draft = OutlineDraft(
        paragraphs=[OutlineParagraphDraft(name="A", question="A?"), OutlineParagraphDraft(name="B", question="")],
        papers=[OutlinePaperDraft(id=1, paragraphs=[2]), OutlinePaperDraft(id=2, paragraphs=[3])],
    )

    sections, _, _ = repair_outline(draft, papers)

    assert [s.name for s in sections] == ["A"] and 2 in missing_numbers(sections, papers)


def test_a_listed_paragraph_named_like_the_background_is_renamed() -> None:
    papers, _ = _real_papers_and_units(None)
    draft = _draft(["Background"], {1: [1], 2: [2]})

    sections, _, _ = repair_outline(draft, papers)

    assert [s.name for s in sections] == [BACKGROUND_SECTION_NAME, "Background (2)"]


def test_an_outline_with_the_background_after_another_section_is_invalid() -> None:
    with pytest.raises(ValueError, match="first section"):
        Outline(
            sections=[
                OutlineSection(name="A", definition="A?", paper_ids=["p1"]),
                OutlineSection(name=BACKGROUND_SECTION_NAME, definition=BACKGROUND_SECTION_DEFINITION, paper_ids=["p2"]),
            ]
        )


# --- cache ---


def test_cache_key_depends_on_version_model_question_paper_set_and_outline_input(monkeypatch) -> None:
    papers, units = _real_papers_and_units()
    cards = build_paper_cards(papers, units)
    ids = [paper.id for paper in papers]
    base = _outline_cache_key("q", "m", ids, cards)

    assert base == _outline_cache_key("q", "m", list(reversed(ids)), cards)
    assert base != _outline_cache_key("q", "m2", ids, cards)
    assert base != _outline_cache_key("q2", "m", ids, cards)
    assert base != _outline_cache_key("q", "m", ids[:-1], cards)
    assert base != _outline_cache_key("q", "m", ids, build_paper_cards(papers, []))  # other units, other input
    monkeypatch.setattr("app.services.outline.OUTLINE_PROMPT_VERSION", "v-next")
    assert base != _outline_cache_key("q", "m", ids, cards)


# --- pipeline wiring ---


def _fake_papers(count: int) -> list[Paper]:
    return [Paper(id=f"p{i}", title=f"Paper {i}", abstract=f"Abstract {i}", source="arxiv") for i in range(count)]


def _pipeline(outline_builder):
    papers = _fake_papers(4)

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
        sections=[
            OutlineSection(name="A", definition="A question", paper_ids=[p.id for p in papers[:2]]),
            OutlineSection(name="B", definition="B question", paper_ids=[p.id for p in papers[1:]]),
        ],
        warnings=["note from outline"],
    )


async def _noop_status(event) -> None:
    pass


@pytest.mark.anyio
async def test_pipeline_full_mode_stores_outline_and_its_warnings() -> None:
    builder = AsyncMock(side_effect=lambda q, papers, units, s: _two_section_outline(papers))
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
    papers = _fake_papers(4)

    class RecordingSearchAgent:
        async def run(self, question: str, limit: int) -> SearchResults:
            seen.append(limit)
            return SearchResults(papers=papers, warnings=[])

    pipeline = _pipeline(AsyncMock(side_effect=lambda q, p, u, s: _two_section_outline(p)))
    pipeline.search_agent = RecordingSearchAgent()

    await pipeline.run("r1", "question", _noop_status)

    assert seen == [20]
