"""Group-plan writer (DEC-EVAL-21, arm A3-g). Papers, units, concepts and outline are the saved output of a real
VERA-Core run on the OARelatedWork dev targets (`data/oarw/sample`, not in git); only the two LLM calls are replaced by
stubs that read the real cards and plan they are given."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.config import Settings
from app.evaluation.eval_compare import report_metrics
from app.evaluation.integrity_checker import evaluate_structural_integrity
from app.models import (
    GROUP_PLAN_KINDS,
    GROUP_PLAN_SINGLE,
    GroupPlanDraft,
    GroupPlanItemDraft,
    ResearchReport,
    RhetoricalType,
    WriterOutputSchema,
)
from app.services.group_plan import (
    GROUP_PLAN_ATTEMPTS,
    GROUP_PLAN_PROMPT,
    GROUP_WRITER_PROMPT,
    MAX_PAPERS_PER_GROUP,
    _build_group_plan_prompt,
    _cache_key,
    add_single_items,
    assign_sections,
    build_unit_cards,
    fold_group_output,
    group_writer_plan,
    plan_group_items,
    repair_group_plan,
)
from app.services.pipeline import ResearchPipeline, order_papers_in_section, write_group_plan_draft
from app.utils.sentence_tokenizer import extract_citation_labels
import run_benchmark_pipeline as runner

REPORTS_DB = Path(__file__).resolve().parents[1] / "data" / "oarw" / "sample" / "vera-core.db"


@pytest.fixture(scope="module")
def report() -> ResearchReport:
    if not REPORTS_DB.exists():
        pytest.skip("saved OARW dev reports (data/oarw/sample) are not available")
    row = sqlite3.connect(REPORTS_DB).execute("select payload from reports limit 1").fetchone()
    return ResearchReport.model_validate_json(row[0])


def _rank(report: ResearchReport) -> dict[str, int]:
    by_id = {paper.id: paper for paper in report.papers}
    order = order_papers_in_section([paper.id for paper in report.papers], by_id, report.units, report.concepts)
    return {paper_id: position for position, paper_id in enumerate(order)}


def _settings(tmp_path, **extra) -> Settings:
    return Settings(llm_api_key="test-key", group_plan_cache_path=str(tmp_path / "group_plans.json"), **extra)


def _stub_draft(cards: list[dict]) -> GroupPlanDraft:
    """Three groups over the real cards: papers 0+1, paper 0 again (other unit) + 2, papers 3+4+1."""
    first = lambda i, k=0: cards[i]["units"][k]["id"]
    second = 1 if len(cards[0]["units"]) > 1 else 0
    return GroupPlanDraft(
        groups=[
            GroupPlanItemDraft(kind="common_approach", point="A shared point.", unit_ids=[first(0), first(1)]),
            GroupPlanItemDraft(kind="Contrast", point="Another point.", unit_ids=[first(0, second), first(2)]),
            GroupPlanItemDraft(kind="made_up", point="Third point.", unit_ids=[first(3), first(4), first(1, len(cards[1]["units"]) - 1)]),
        ]
    )


def _stub_writer(prompt: str) -> str:
    plan = json.loads(prompt.split("Plan:\n", 1)[1])
    return json.dumps(
        [
            {
                "name": entry["name"],
                "sentences": [
                    {
                        "text": " and ".join(f"{p['title'][:25]} states a fact [{p['label']}]" for p in entry["papers"]) + ".",
                        "unit_ids": [u["id"] for p in entry["papers"] for u in p["units"]][:2],
                    }
                ],
            }
            for entry in plan
        ]
    )


def test_cards_number_units_globally_and_map_back(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    numbers = [entry["id"] for card in cards for entry in card["units"]]
    assert numbers == list(range(1, len(numbers) + 1))
    assert set(int_map.values()) == {unit.unit_id for unit in report.units}
    assert len(int_map) == len(report.units) == len(paper_of_number)
    assert [card["label"] for card in cards] == sorted({card["label"] for card in cards}, key=lambda l: int(l[1:]))


def test_repair_drops_unknown_duplicates_and_weak_groups(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    a, b = cards[0]["units"][0]["id"], cards[1]["units"][0]["id"]
    draft = GroupPlanDraft(
        groups=[
            GroupPlanItemDraft(kind="contrast", point="p1", unit_ids=[a, b, 99999]),
            GroupPlanItemDraft(kind="contrast", point="p2", unit_ids=[a, cards[2]["units"][0]["id"]]),  # a already used
            GroupPlanItemDraft(kind="contrast", point="", unit_ids=[cards[3]["units"][0]["id"], cards[4]["units"][0]["id"]]),
        ]
    )
    items, warnings = repair_group_plan(draft, paper_of_number, _rank(report), groups_per_paper=2)
    assert [item.item_id for item in items] == ["G1"]
    assert len(items[0].paper_ids) == 2 and len(set(items[0].unit_numbers)) == 2
    assert any("unknown unit number 99999" in w for w in warnings)
    assert any("two groups" in w for w in warnings)
    assert sum("dissolved" in w for w in warnings) == 2  # p2 left with one paper, p3 has no point


def test_repair_normalizes_kind_and_caps_groups_per_paper(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    items, warnings = repair_group_plan(_stub_draft(cards), paper_of_number, _rank(report), groups_per_paper=1)
    assert all(item.kind in GROUP_PLAN_KINDS for item in items)
    assert [item.kind for item in items][:1] == ["common_approach"]
    # paper 0 may be in one group only: the second group loses its units and is dissolved
    first_papers = set(items[0].paper_ids)
    assert all(not (first_papers & set(item.paper_ids)) for item in items[1:])
    assert any("already in 1 groups" in w for w in warnings)


def test_repair_keeps_multi_membership_through_different_units(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    if len(cards[0]["units"]) < 2:
        pytest.skip("first paper has a single unit")
    items, _ = repair_group_plan(_stub_draft(cards), paper_of_number, _rank(report), groups_per_paper=2)
    paper0 = report.papers[0].id
    memberships = [item for item in items if paper0 in item.paper_ids]
    assert len(memberships) == 2
    assert not set(memberships[0].unit_numbers) & set(memberships[1].unit_numbers)


def test_large_group_is_kept_with_a_warning(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    ids = [card["units"][0]["id"] for card in cards[: MAX_PAPERS_PER_GROUP + 1]]
    draft = GroupPlanDraft(groups=[GroupPlanItemDraft(kind="common_approach", point="Big.", unit_ids=ids)])
    items, warnings = repair_group_plan(draft, paper_of_number, _rank(report), groups_per_paper=2)
    assert len(items[0].paper_ids) == MAX_PAPERS_PER_GROUP + 1
    assert any("above" in w for w in warnings)


def test_singles_cover_every_paper_left_out(report):
    cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units)
    rank = _rank(report)
    items, _ = repair_group_plan(_stub_draft(cards), paper_of_number, rank, groups_per_paper=2)
    everything = add_single_items(items, paper_of_number, rank)
    covered = [paper_id for item in everything for paper_id in item.paper_ids]
    assert set(covered) == {unit.paper_id for unit in report.units}
    singles = [item for item in everything if item.kind == GROUP_PLAN_SINGLE]
    assert all(len(item.paper_ids) == 1 for item in singles)
    assert [item.item_id for item in singles] == [f"S{n}" for n in range(1, len(singles) + 1)]


def test_plan_is_cached_and_retried_then_raises(report, tmp_path):
    settings = _settings(tmp_path)
    rank = _rank(report)
    calls: list[int] = []

    def planner(question, cards):
        calls.append(1)
        return _stub_draft(cards)

    first, *_ = plan_group_items(report.question, report.papers, report.units, settings, 2, rank, planner)
    again, *_ = plan_group_items(report.question, report.papers, report.units, settings, 2, rank, planner)
    assert len(calls) == 1 and [i.model_dump() for i in first] == [i.model_dump() for i in again]

    unusable_calls: list[int] = []

    def unusable(question, cards):
        """Proposes a group, but one that repair dissolves (no point): an answer that cannot be used."""
        unusable_calls.append(1)
        return GroupPlanDraft(
            groups=[GroupPlanItemDraft(kind="contrast", point="", unit_ids=[cards[0]["units"][0]["id"], cards[1]["units"][0]["id"]])]
        )

    with pytest.raises(ValueError, match="no group of at least 2 papers"):
        plan_group_items(report.question + " ", report.papers, report.units, settings, 2, rank, unusable)
    assert len(unusable_calls) == GROUP_PLAN_ATTEMPTS


def test_empty_plan_is_accepted_and_every_paper_gets_a_single(report, tmp_path):
    settings = _settings(tmp_path)
    rank = _rank(report)
    calls: list[int] = []

    def empty(question, cards):
        calls.append(1)
        return GroupPlanDraft(groups=[])

    items, _, _, paper_of_number, warnings = plan_group_items(
        report.question, report.papers, report.units, settings, 2, rank, empty
    )
    assert len(calls) == 1
    assert items and all(item.kind == GROUP_PLAN_SINGLE for item in items)
    assert {paper_id for item in items for paper_id in item.paper_ids} == set(paper_of_number.values())
    assert any("proposed no group" in w for w in warnings)
    plan_group_items(report.question, report.papers, report.units, settings, 2, rank, empty)
    assert len(calls) == 1  # the empty answer is cached like any other


def test_prompts_use_the_pipeline_role_labels_and_the_group_cap(report):
    cards, _, _ = build_unit_cards(report.papers, report.units)
    roles = {entry["role"] for card in cards for entry in card["units"]}
    assert roles <= {role.value for role in RhetoricalType}
    prompt = _build_group_plan_prompt(report.question, cards, groups_per_paper=3)
    assert "<<" not in prompt.split("### INPUT", 1)[0] and "at most 3 groups" in prompt
    for text in (GROUP_PLAN_PROMPT, GROUP_WRITER_PROMPT):
        for stale in ('"Problem"', '"Dataset"', '"Method"', '"Result"', "verified factual", "max_sentences", "Verbatim Unit IDs"):
            assert stale not in text
        assert all(f'"{role.value}"' in text for role in RhetoricalType)
    key_a = _cache_key(report.question, "m", cards, 2)
    assert key_a != _cache_key(report.question, "m", cards, 3)


def _example_blocks(prompt: str) -> list[tuple]:
    """(input, output) JSON pairs of the few-shot examples written inside a prompt."""

    decoder = json.JSONDecoder()
    section = prompt.split("### 7. EXAMPLES", 1)[1].split("### 8. STOP CONDITION", 1)[0]
    pairs = []
    for block in section.split("Example ")[1:]:
        rest = block.split("Input:\n", 1)[1]
        data_in, end = decoder.raw_decode(rest)
        data_out, _ = decoder.raw_decode(rest[end:].split("Output:\n", 1)[1])
        pairs.append((data_in, data_out))
    return pairs


def test_planner_examples_obey_the_planner_rules():
    blocks = _example_blocks(GROUP_PLAN_PROMPT)
    assert len(blocks) == 5
    cap = Settings(llm_api_key="k").writer_sentences_per_paper
    for data_in, groups in blocks:
        units = [(card["label"], unit) for card in data_in["papers"] for unit in card["units"]]
        paper_of_number = {unit["id"]: label for label, unit in units}
        assert len(paper_of_number) == len(units)  # unit numbers are unique inside one example
        assert {unit["role"] for _, unit in units} <= {role.value for role in RhetoricalType}
        rank = {card["label"]: position for position, card in enumerate(data_in["papers"])}
        items, warnings = repair_group_plan(GroupPlanDraft.model_validate(groups), paper_of_number, rank, cap)
        # nothing dropped, dissolved or capped: the example is already a valid plan
        assert warnings == [] and len(items) == len(groups)
        assert [item.kind for item in items] == [group["kind"] for group in groups]


def test_writer_examples_obey_the_writer_rules():
    blocks = _example_blocks(GROUP_WRITER_PROMPT)
    assert len(blocks) == 5
    for plan, answer in blocks:
        assert [entry["name"] for entry in answer] == [entry["name"] for entry in plan]
        assert WriterOutputSchema.model_validate(answer).sections
        for entry, out in zip(plan, answer):
            assert set(entry) <= {"item", "name", "kind", "point", "papers"}
            assert entry["kind"] in GROUP_PLAN_KINDS + (GROUP_PLAN_SINGLE,)
            assert (entry["kind"] == GROUP_PLAN_SINGLE) == ("point" not in entry)
            assert len(out["sentences"]) == 1
            sentence = out["sentences"][0]
            assert set(extract_citation_labels(sentence["text"])) == {paper["label"] for paper in entry["papers"]}
            unit_numbers = {unit["id"] for paper in entry["papers"] for unit in paper["units"]}
            assert sentence["unit_ids"] and set(sentence["unit_ids"]) <= unit_numbers
            if re.search(r"\[R\d+(?:,\s*R\d+)+\]", sentence["text"]):  # a joint citation only for common_approach
                assert entry["kind"] == "common_approach"


def test_sections_follow_the_outline_and_writer_plan_lists_only_chosen_units(report, tmp_path):
    rank = _rank(report)
    items, cards, int_map, paper_of_number, _ = plan_group_items(
        report.question, report.papers, report.units, _settings(tmp_path), 2, rank, lambda q, c: _stub_draft(c)
    )
    ordered = assign_sections(items, report.outline, rank)
    section_names = [section.name for section in report.outline.sections] + ["General context"]
    positions = [section_names.index(name) for name, _ in ordered]
    assert positions == sorted(positions)
    plan = group_writer_plan(ordered, report.papers, cards, paper_of_number)
    assert [entry["name"] for entry in plan] == [item.item_id for _, item in ordered]
    assert [entry["item"] for entry in plan] == list(range(1, len(plan) + 1))
    for entry, (_, item) in zip(plan, ordered):
        assert "max_sentences" not in entry and "id" not in entry
        assert len(entry["papers"]) == len(item.paper_ids)
        assert sum(len(p["units"]) for p in entry["papers"]) == len(item.unit_numbers)
        assert ("point" in entry) == (item.kind != GROUP_PLAN_SINGLE)


def test_fold_flags_leakage_and_missing_members(report, tmp_path):
    rank = _rank(report)
    items, *_ = plan_group_items(
        report.question, report.papers, report.units, _settings(tmp_path), 2, rank, lambda q, c: _stub_draft(c)
    )
    ordered = assign_sections(items, report.outline, rank)
    group = next(item for _, item in ordered if item.kind != GROUP_PLAN_SINGLE)
    label = {paper.id: f"R{i}" for i, paper in enumerate(report.papers, start=1)}
    outside = next(label[p.id] for p in report.papers if p.id not in group.paper_ids)
    answer = WriterOutputSchema.model_validate(
        [{"name": group.item_id, "sentences": [{"text": f"Only one [{label[group.paper_ids[0]]}] and a stray [{outside}].", "unit_ids": [1]}]}]
    )
    folded, section_plan, flags = fold_group_output(answer, ordered, report.papers)
    assert any("Group leakage" in f and outside in f for f in flags)
    assert any("Group member not cited" in f for f in flags)
    assert sum(len(s.sentences) for s in folded.sections) == 1
    assert sum(entry["max_sentences"] for entry in section_plan) == 1
    assert folded.sections[0].sentences[0].relation == group.kind


def test_end_to_end_draft_cites_groups_and_records_relations(report, tmp_path):
    settings = _settings(tmp_path)
    draft = write_group_plan_draft(
        report.question, report.outline, report.papers, report.units, report.concepts,
        report.synthesis.open_gaps, settings, planner=lambda q, c: _stub_draft(c), writer=_stub_writer,
    )
    assert draft.diagnostics["writer_mode"] == "groups"
    assert draft.diagnostics["groups"] == 3
    assert draft.diagnostics["groups"] + draft.diagnostics["single_sentences"] == draft.diagnostics["sentences"]
    assert not [f for f in draft.citation_flags if f.startswith(("Group leakage", "Group member"))]
    assert {s.relation for s in draft.sentences} <= set(GROUP_PLAN_KINDS) | {GROUP_PLAN_SINGLE}
    full = report.model_copy(update={"related_work_markdown": draft.markdown, "writer_trace": draft.sentences, "writer_diagnostics": draft.diagnostics})
    _, parsed = evaluate_structural_integrity(full)
    metrics = report_metrics(full, parsed)
    assert metrics["multi_paper_share"] == pytest.approx(draft.diagnostics["groups"] / draft.diagnostics["sentences"])
    assert "## References" in draft.markdown


def test_writer_mode_selects_the_group_writer_and_the_arm():
    assert Settings(llm_api_key="k").writer_mode == "sections"
    arm = runner.settings_for_arm(Settings(llm_api_key="k"), "vera-groupplan")
    assert arm.writer_mode == "groups" and arm.outline_mode == "sections"
    assert "vera-groupplan" in runner.ARMS
    assert ResearchPipeline(settings=arm).group_plan_writer is write_group_plan_draft
