"""Group-plan writer (DEC-EVAL-21, arm A3-g). Papers, units, concepts and outline are the saved output of a real
VERA-Core run on the OARelatedWork dev targets (`data/oarw/sample`, not in git); only the two LLM calls are replaced by
stubs that read the real cards and plan they are given."""

from __future__ import annotations

import difflib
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
    WriterOutputSchema,
)

RHETORICAL_ROLES = {"BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER"}
from app.services.group_plan import (
    GROUP_PLAN_ATTEMPTS,
    GROUP_PLAN_PROMPT,
    GROUP_WRITER_PROMPT,
    MAX_PAPERS_PER_GROUP,
    _build_group_plan_prompt,
    _cache_key,
    _llm_group_planner,
    add_single_items,
    assign_sections,
    build_unit_cards,
    fold_group_output,
    group_writer_plan,
    plan_group_items,
    render_group_plan_prompt,
    repair_group_plan,
)
from app.services.pipeline import ResearchPipeline, order_papers_in_section, write_group_plan_draft
from app.utils.sentence_tokenizer import extract_citation_labels
import run_benchmark_pipeline as runner
from tests import real_reports

REPORTS_DB = Path(__file__).resolve().parents[1] / "data" / "oarw" / "sample" / "vera-core.db"


@pytest.fixture(scope="module")
def report() -> ResearchReport:
    if not REPORTS_DB.exists():
        pytest.skip("saved OARW dev reports (data/oarw/sample) are not available")
    return real_reports.load_reports(REPORTS_DB, limit=1)[0]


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
            GroupPlanItemDraft(kind="support", point="A shared point.", unit_ids=[first(0), first(1)]),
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
            GroupPlanItemDraft(kind="conflict", point="p1", unit_ids=[a, b, 99999]),
            GroupPlanItemDraft(kind="conflict", point="p2", unit_ids=[a, cards[2]["units"][0]["id"]]),  # a already used
            GroupPlanItemDraft(kind="conflict", point="", unit_ids=[cards[3]["units"][0]["id"], cards[4]["units"][0]["id"]]),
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
    assert [item.kind for item in items][:1] == ["support"]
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
    draft = GroupPlanDraft(groups=[GroupPlanItemDraft(kind="support", point="Big.", unit_ids=ids)])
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
            groups=[GroupPlanItemDraft(kind="conflict", point="", unit_ids=[cards[0]["units"][0]["id"], cards[1]["units"][0]["id"]])]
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
    roles = {entry.get("role") for card in cards for entry in card["units"] if "role" in entry}
    assert roles <= RHETORICAL_ROLES
    prompt = _build_group_plan_prompt(report.question, cards, groups_per_paper=3)
    assert "<<" not in prompt.split("### INPUT", 1)[0] and "at most 3 groups" in prompt
    for text in (GROUP_PLAN_PROMPT, GROUP_WRITER_PROMPT):
        for stale in ('"Problem"', '"Dataset"', '"Method"', '"Result"', "verified factual", "max_sentences", "Verbatim Unit IDs"):
            assert stale not in text
        assert all(f'"{role}"' in text for role in RHETORICAL_ROLES)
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
    assert len(blocks) == 6
    cap = Settings(llm_api_key="k").writer_sentences_per_paper
    for data_in, groups in blocks:
        units = [(card["label"], unit) for card in data_in["papers"] for unit in card["units"]]
        paper_of_number = {unit["id"]: label for label, unit in units}
        assert len(paper_of_number) == len(units)  # unit numbers are unique inside one example
        assert {unit["role"] for _, unit in units} <= RHETORICAL_ROLES
        rank = {card["label"]: position for position, card in enumerate(data_in["papers"])}
        items, warnings = repair_group_plan(GroupPlanDraft.model_validate(groups), paper_of_number, rank, cap)
        # nothing dropped, dissolved or capped: the example is already a valid plan
        assert warnings == [] and len(items) == len(groups)
        assert all(item.kind == "other" for item in items)  # the retired planner kinds are not relations: the repair reads them as "other" (DEC-ARCH-36)
        assert [item.rationale for item in items] == [group["rationale"] for group in groups]
        assert all(item.rationale for item in items)  # the rationale comes before kind and point
        assert [list(group)[:3] for group in groups] == [["rationale", "kind", "point"]] * len(groups)
    assert {group["kind"] for _, groups in blocks for group in groups} >= {"same_problem", "extension", "contrast"}  # the retired planner prompt keeps its own kind names


def test_rationale_variants_differ_only_in_the_rationale():
    before = render_group_plan_prompt("before")
    assert before == GROUP_PLAN_PROMPT  # the shipped prompt is the "before" condition, byte for byte
    assert "rationale" not in render_group_plan_prompt("none").lower()
    assert render_group_plan_prompt("after").lower().count("rationale") == before.lower().count("rationale")
    for mode in ("none", "after"):
        text = render_group_plan_prompt(mode)
        diff = difflib.unified_diff(before.splitlines(), text.splitlines(), lineterm="", n=0)
        changed = [line[1:].strip() for line in diff if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        assert changed
        for line in changed:  # only the rationale rule, key and heading, the comma moved to unit_ids, the plain checklist
            assert "ationale" in line or line.startswith('"unit_ids"') or "CHECKLIST" in line or line.startswith("Write nothing outside the JSON"), line
    with pytest.raises(ValueError):
        render_group_plan_prompt("sideways")


def test_rationale_variants_keep_the_examples_valid():
    cap = Settings(llm_api_key="k").writer_sentences_per_paper
    for mode, order in (
        ("before", ["rationale", "kind", "point", "unit_ids"]),
        ("none", ["kind", "point", "unit_ids"]),
        ("after", ["kind", "point", "unit_ids", "rationale"]),
    ):
        blocks = _example_blocks(render_group_plan_prompt(mode))
        assert len(blocks) == 6
        for data_in, groups in blocks:
            paper_of_number = {unit["id"]: card["label"] for card in data_in["papers"] for unit in card["units"]}
            rank = {card["label"]: position for position, card in enumerate(data_in["papers"])}
            items, warnings = repair_group_plan(GroupPlanDraft.model_validate(groups), paper_of_number, rank, cap)
            assert warnings == [] and len(items) == len(groups)
            assert all(list(group) == order for group in groups)
            assert all(bool(item.rationale) == ("rationale" in order) for item in items)


def test_rationale_mode_reaches_the_planner_prompt_and_the_cache_key(report, monkeypatch):
    assert Settings(llm_api_key="k").group_plan_rationale == "before"
    with pytest.raises(ValueError):
        Settings(llm_api_key="k", group_plan_rationale="sideways")
    cards, _, _ = build_unit_cards(report.papers, report.units, report.outline, report.concepts)
    keys = {mode: _cache_key(report.question, "m", cards, 2, mode) for mode in ("before", "none", "after")}
    assert len(set(keys.values())) == 3 and keys["before"] == _cache_key(report.question, "m", cards, 2)
    seen: list[tuple[str, float]] = []
    monkeypatch.setattr("app.services.group_plan.complete_text", lambda settings, prompt: "[]")
    for mode in ("none", "after"):
        planner = _llm_group_planner(
            Settings(llm_api_key="k", group_plan_rationale=mode), lambda prompt, raw, seconds: seen.append((prompt, seconds))
        )
        assert planner(report.question, cards).groups == []
    assert "rationale" not in seen[0][0].split("### INPUT", 1)[0].lower() and '"rationale"' in seen[1][0]
    assert all(seconds >= 0 for _, seconds in seen)


def test_writer_examples_obey_the_writer_rules():
    blocks = _example_blocks(GROUP_WRITER_PROMPT)
    assert len(blocks) == 8
    omitted_seen = 0
    splits_seen = 0
    for plan, answer in blocks:
        assert [entry["name"] for entry in answer] == [entry["name"] for entry in plan]
        assert WriterOutputSchema.model_validate(answer).sections
        for entry, out in zip(plan, answer):
            assert set(entry) <= {"item", "name", "kind", "point", "section", "section_definition", "papers"}
            assert entry["section"]
            assert entry["kind"] in GROUP_PLAN_KINDS + (GROUP_PLAN_SINGLE,)
            assert (entry["kind"] == GROUP_PLAN_SINGLE) == ("point" not in entry)
            sentences = out["sentences"]
            assert sentences
            members = {paper["label"] for paper in entry["papers"]}
            omitted = set(out.get("omitted", []))
            omitted_seen += len(omitted)
            assert omitted <= members and omitted != members
            cited = [label for sentence in sentences for label in extract_citation_labels(sentence["text"])]
            assert set(cited) == members - omitted and len(cited) == len(set(cited))  # each paper once across the item
            unit_numbers = {unit["id"] for paper in entry["papers"] for unit in paper["units"]}
            years = [paper["year"] for paper in entry["papers"] if "year" in paper]
            assert years == sorted(years)  # papers are listed oldest first
            if len(sentences) > 1:  # a split item: no sentence joins papers, no connective between them
                splits_seen += 1
                assert all(len(set(extract_citation_labels(s["text"]))) == 1 for s in sentences)
            for sentence in sentences:
                assert sentence["unit_ids"] and set(sentence["unit_ids"]) <= unit_numbers
                if re.search(r"\[R\d+(?:,\s*R\d+)+\]", sentence["text"]):  # a joint citation only for support
                    assert entry["kind"] == "support"
    assert omitted_seen == 1  # exactly one example shows the escape hatch
    assert splits_seen == 1  # exactly one example shows the split


def test_sections_follow_the_outline_and_writer_plan_lists_only_chosen_units(report, tmp_path):
    rank = _rank(report)
    items, cards, int_map, paper_of_number, _ = plan_group_items(
        report.question, report.papers, report.units, _settings(tmp_path), 2, rank, lambda q, c: _stub_draft(c),
        report.outline, report.concepts,
    )
    ordered = assign_sections(items, report.outline, rank)
    section_names = [section.name for section in report.outline.sections] + ["General context"]
    positions = [section_names.index(name) for name, _ in ordered]
    assert positions == sorted(positions)
    plan = group_writer_plan(ordered, report.papers, cards, paper_of_number, report.outline)
    assert [entry["name"] for entry in plan] == [item.item_id for _, item in ordered]
    assert [entry["item"] for entry in plan] == list(range(1, len(plan) + 1))
    definitions = {section.name: section.definition for section in report.outline.sections}
    years = {paper.id: paper.year for paper in report.papers}
    for entry, (heading, item) in zip(plan, ordered):
        assert "max_sentences" not in entry and "id" not in entry
        assert entry["section"] == heading
        assert entry["section_definition"] == (definitions.get(heading) or "Papers that fit no thematic section.")
        assert [paper.get("year") for paper in entry["papers"]] == [years[pid] for pid in item.paper_ids]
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
    assert [entry["name"] for entry in section_plan] == [s.name for s in folded.sections]
    assert folded.sections[0].sentences[0].relation == group.kind


def _first_group(report, tmp_path, groups_per_paper: int = 2):
    rank = _rank(report)
    items, *_ = plan_group_items(
        report.question, report.papers, report.units, _settings(tmp_path), groups_per_paper, rank, lambda q, c: _stub_draft(c)
    )
    ordered = assign_sections(items, report.outline, rank)
    group = next(item for _, item in ordered if item.kind != GROUP_PLAN_SINGLE)
    label = {paper.id: f"R{i}" for i, paper in enumerate(report.papers, start=1)}
    return ordered, group, [label[pid] for pid in group.paper_ids]


def test_omitted_member_is_flagged_separately_and_may_not_be_cited(report, tmp_path):
    ordered, group, labels = _first_group(report, tmp_path)
    first, *rest = labels
    if not rest:
        pytest.skip("the first group has a single paper")
    sentence = [{"text": " ".join(f"claim [{label}]" for label in rest), "unit_ids": [1]}]

    def fold(**extra):
        answer = WriterOutputSchema.model_validate([{"name": group.item_id, "sentences": sentence, **extra}])
        return fold_group_output(answer, ordered, report.papers)[2]

    flags = fold(omitted=[first])
    assert any(f.startswith("Group member omitted by the writer") and first in f for f in flags)
    assert not any(f.startswith(("Group member not cited", "Group leakage")) for f in flags)
    # citing a paper that was declared omitted is leakage
    cited_anyway = WriterOutputSchema.model_validate(
        [{"name": group.item_id, "sentences": [{"text": " ".join(f"claim [{l}]" for l in labels), "unit_ids": [1]}], "omitted": [first]}]
    )
    assert any("Group leakage" in f for f in fold_group_output(cited_anyway, ordered, report.papers)[2])
    # omitting every member, or a label outside the group, is ignored with a flag
    assert any("omitted every member" in f for f in fold(omitted=labels))
    assert any("outside the group" in f for f in fold(omitted=["R9999"]))
    assert WriterOutputSchema.model_validate([{"name": "G1", "sentences": [], "omitted": None}]).sections[0].omitted == []


def test_split_item_keeps_every_sentence_and_is_flagged(report, tmp_path):
    ordered, group, labels = _first_group(report, tmp_path)
    if len(labels) < 2:
        pytest.skip("the first group has a single paper")
    sentences = [{"text": f"claim [{label}]", "unit_ids": [1]} for label in labels]
    answer = WriterOutputSchema.model_validate([{"name": group.item_id, "sentences": sentences}])
    folded, _, flags = fold_group_output(answer, ordered, report.papers)
    assert any(f.startswith("Group split by the writer") and group.item_id in f for f in flags)
    assert not any(f.startswith(("Group member not cited", "Group leakage")) for f in flags)
    kept = [s for section in folded.sections for s in section.sentences]
    assert [s.text for s in kept] == [s["text"] for s in sentences] and {s.relation for s in kept} == {group.kind}
    # a split that drops one member is still flagged as missing
    partial = WriterOutputSchema.model_validate([{"name": group.item_id, "sentences": sentences[:1]}])
    assert any("Group member not cited" in f for f in fold_group_output(partial, ordered, report.papers)[2])


def test_rationale_and_alternative_survive_the_repair(report):
    cards, _, paper_of_number = build_unit_cards(report.papers, report.units)
    draft = GroupPlanDraft(
        groups=[
            GroupPlanItemDraft(
                rationale="  Both units name\nthe same task. ",
                kind="Same Problem",
                point="A shared problem.",
                unit_ids=[cards[0]["units"][0]["id"], cards[1]["units"][0]["id"]],
            )
        ]
    )
    items, warnings = repair_group_plan(draft, paper_of_number, _rank(report), groups_per_paper=2)
    assert warnings == [] and items[0].kind == "alternative" and "alternative" in GROUP_PLAN_KINDS
    assert items[0].rationale == "Both units name the same task."


def test_cards_carry_year_section_and_concept_hints(report):
    cards, _, _ = build_unit_cards(report.papers, report.units, report.outline, report.concepts)
    paper_of = {f"R{i}": paper for i, paper in enumerate(report.papers, start=1)}
    first_section: dict[str, str] = {}
    for section in report.outline.sections:
        for paper_id in section.paper_ids:
            first_section.setdefault(paper_id, section.name)
    concept_names = {m.text for concept in report.concepts for m in concept.member_mentions}
    assert any("methods" in card or "tasks" in card for card in cards)
    labels = {card["label"] for card in cards}
    for card in cards:
        paper = paper_of[card["label"]]
        assert card.get("year") == paper.year
        assert card["section"] == first_section.get(paper.id, "General context")
        assert set(card.get("methods", []) + card.get("tasks", [])) <= concept_names
        for relation in card.get("related", []):
            assert relation["paper"] in labels and relation["kind"] in ("alternative", "same_method")
            partner = next(c for c in cards if c["label"] == relation["paper"])
            assert {"paper": card["label"], "kind": relation["kind"], "concept": relation["concept"]} in partner["related"]
        assert list(card)[-1] == "units"
    # without the outline and the concepts a card keeps only what it had before
    plain, _, _ = build_unit_cards(report.papers, report.units)
    assert all(not ({"section", "methods", "tasks", "related"} & set(card)) for card in plain)


def test_planner_receives_the_hints_in_its_cards(report, tmp_path):
    seen: list[list[dict]] = []

    def planner(question, cards):
        seen.append(cards)
        return _stub_draft(cards)

    plan_group_items(
        report.question, report.papers, report.units, _settings(tmp_path), 2, _rank(report), planner,
        report.outline, report.concepts,
    )
    assert seen and all("section" in card for card in seen[0])
    prompt = _build_group_plan_prompt(report.question, seen[0], 2)
    assert '"section"' in prompt.split("### INPUT", 1)[1]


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


def test_writer_mode_selects_the_group_writer():
    settings = Settings(llm_api_key="k")
    assert settings.writer_mode == "groups"
    assert ResearchPipeline(settings=settings).group_plan_writer is write_group_plan_draft
    assert not {"vera-groupplan", "vera-partition", "vera-grouped"} & set(runner.ARMS)  # arms of the older outline
