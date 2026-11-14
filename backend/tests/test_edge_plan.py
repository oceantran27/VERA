from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.models import EdgeDraft, EdgesDraft, GroupPlanDraft, Outline, Paper
from app.services.edge_plan import (
    EDGE_KIND,
    EDGE_MAX_PER_PAPER,
    EDGE_PLAN_ATTEMPTS,
    build_edge_cards,
    edge_planner,
    edges_to_group_draft,
    render_edge_prompt,
    validate_edges,
)
from app.services.group_plan import build_unit_cards, plan_group_items, repair_group_plan
from app.services.outline import build_cluster_outline
from app.services.sentence_units import sentences_as_units

# Real input only (CLAUDE.md §4): the paper sets are the cited papers of the OARelatedWork dev targets, the clusters come
# from the real grouping (`build_cluster_outline` with its deterministic fallback names, so no LLM call), the sentences
# from `sentences_as_units`, the cards from `build_unit_cards`. There is no real LLM answer of the edge step yet (the
# prompt is a draft the author tunes before the first paid run), so the edge drafts below are built from these real
# sentences to test the checker and the grouping; replace them by cached real answers after the first dev run.
_OARW = Path(__file__).resolve().parents[1] / "data" / "oarw"
# The dev set when present, else the test split (the real input of the lean-edge runs, CLAUDE.md §4).
PAPERS_FILE = next((p for p in (_OARW / "sample" / "papers.json", _OARW / "test" / "papers.json") if p.exists()), _OARW / "sample" / "papers.json")

pytestmark = pytest.mark.skipif(not PAPERS_FILE.exists(), reason="data/oarw/sample/papers.json and data/oarw/test/papers.json are not available")

QUESTION = "question"


class Case:
    def __init__(self, papers: list[Paper], outline: Outline) -> None:
        self.papers = papers
        self.outline = outline
        self.units = [unit for paper in papers for unit in sentences_as_units(paper.id, paper.abstract or "")]
        self.cards, self.int_map, self.paper_of_number = build_unit_cards(papers, self.units, outline)
        self.label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
        self.paper_of_label = {label: paper_id for paper_id, label in self.label_of.items()}
        self.years = {paper.id: paper.year for paper in papers}

    def section_cards(self, section) -> list[dict]:
        return [card for card in self.cards if card["section"] == section.name]

    def first_unit(self, paper_id: str) -> int:
        return next(number for number, owner in self.paper_of_number.items() if owner == paper_id)

    def clusters(self):
        return [section for section in self.outline.sections if len(section.paper_ids) >= 2]


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    def failing_namer(question, cards, correction=None):
        raise ValueError("no usable answer")

    result = []
    settings = Settings().model_copy(update={"outline_cache_path": None})
    for papers in json.loads(PAPERS_FILE.read_text(encoding="utf-8")).values():
        paper_list = [Paper(**paper) for paper in papers]
        outline = asyncio.run(build_cluster_outline(QUESTION, paper_list, [], settings, namer=failing_namer))
        result.append(Case(paper_list, outline))
    return result


def _edge(case: Case, a_paper: str, b_paper: str, relation: str = "same_approach", **override) -> EdgeDraft:
    fields = {
        "a": case.label_of[a_paper],
        "b": case.label_of[b_paper],
        "relation": relation,
        "a_sentence": case.first_unit(a_paper),
        "b_sentence": case.first_unit(b_paper),
    }
    fields.update(override)
    return EdgeDraft(**fields)


def _validate(case: Case, section, edges: list[EdgeDraft], max_edges: int = 99):
    labels = {card["label"]: case.paper_of_label[card["label"]] for card in case.section_cards(section)}
    return validate_edges(EdgesDraft(edges=edges), labels, case.paper_of_number, case.years, max_edges)


# --- the draft types --------------------------------------------------------------------------------------------------
def test_edge_draft_accepts_a_bare_list_and_integer_labels() -> None:
    draft = EdgesDraft.model_validate([{"a": 3, "b": "R4", "relation": "contrasts", "a_sentence": 1, "b_sentence": 2}])
    assert draft.edges[0].a == "R3" and draft.edges[0].b == "R4"


# --- prompt and cards ---------------------------------------------------------------------------------------------------
def test_edge_cards_hold_the_original_sentences_with_their_unit_numbers(cases) -> None:
    for case in cases:
        for section in case.clusters():
            for entry, card in zip(build_edge_cards(case.section_cards(section)), case.section_cards(section)):
                assert set(entry) <= {"label", "title", "year", "sentences"}  # no planner hints
                assert entry["sentences"] == [{"id": unit["id"], "text": unit["text"]} for unit in card["units"]]
                paper = next(p for p in case.papers if case.label_of[p.id] == entry["label"])
                assert all(sentence["text"] in paper.abstract for sentence in entry["sentences"])  # nothing rewritten


def test_prompt_has_no_placeholder_left_and_shows_every_sentence_of_the_cluster(cases) -> None:
    case = cases[0]
    section = case.clusters()[0]
    cards = build_edge_cards(case.section_cards(section))
    prompt = render_edge_prompt(QUESTION, f"{section.name} - {section.definition}", cards, 6)
    assert "<<" not in prompt and ">>" not in prompt
    assert "at most 6 pairs" in prompt
    for card in cards:
        for sentence in card["sentences"]:
            assert json.dumps(sentence["text"], ensure_ascii=False)[1:-1] in prompt


# --- validation ---------------------------------------------------------------------------------------------------------
def _pair(case: Case, section) -> tuple[str, str]:
    first, second = section.paper_ids[:2]
    return first, second


def test_a_clean_edge_is_kept_and_symmetric_edges_follow_label_order(cases) -> None:
    for case in cases:
        for section in case.clusters():
            a, b = _pair(case, section)
            low, high = sorted((a, b), key=lambda paper_id: int(case.label_of[paper_id][1:]))
            kept, warnings = _validate(case, section, [_edge(case, high, low, "contrasts")])
            assert warnings == []
            assert (kept[0].a_paper_id, kept[0].b_paper_id) == (low, high)
            assert (kept[0].a_unit, kept[0].b_unit) == (case.first_unit(low), case.first_unit(high))


def test_none_is_dropped_silently_and_other_faults_are_dropped_with_a_warning(cases) -> None:
    case = cases[0]
    section = case.clusters()[0]
    a, b = _pair(case, section)
    outsider = next(p.id for p in case.papers if p.id not in section.paper_ids) if len(case.papers) > len(section.paper_ids) else None
    assert _validate(case, section, [_edge(case, a, b, "none")]) == ([], [])
    kept, warnings = _validate(case, section, [_edge(case, a, b, "improves")])
    assert kept == [] and "unknown relation" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, a)])
    assert kept == [] and "both ends" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentence=case.first_unit(b))])  # a sentence of the other paper
    assert kept == [] and "sentence number" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, b, b_sentence=10_000)])
    assert kept == [] and "sentence number" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, b, a="R999")])
    assert kept == [] and "not a paper of the cluster" in warnings[0]
    if outsider:
        kept, warnings = _validate(case, section, [_edge(case, a, outsider)])
        assert kept == [] and "not a paper of the cluster" in warnings[0]


def test_labels_and_relations_are_read_case_and_space_insensitively(cases) -> None:
    case = cases[0]
    section = case.clusters()[0]
    a, b = _pair(case, section)
    kept, warnings = _validate(
        case, section, [_edge(case, a, b, " Same Approach ", a=case.label_of[a].lower(), b=f" {case.label_of[b]} ")]
    )
    assert warnings == [] and kept[0].relation == "same_approach"


def test_builds_on_must_not_point_to_a_later_paper(cases) -> None:
    found = False
    for case in cases:
        for section in case.clusters():
            members = [p for p in case.papers if p.id in section.paper_ids and p.year is not None]
            for older in members:
                for newer in members:
                    if older.year < newer.year:
                        found = True
                        kept, warnings = _validate(case, section, [_edge(case, older.id, newer.id, "builds_on")])
                        assert kept == [] and "later paper" in warnings[0]
                        kept, warnings = _validate(case, section, [_edge(case, newer.id, older.id, "builds_on")])
                        assert warnings == [] and (kept[0].a_paper_id, kept[0].b_paper_id) == (newer.id, older.id)
    assert found  # the dev targets hold clusters with papers of different years


def test_a_pair_is_kept_once_and_the_edge_cap_keeps_the_first_ones(cases) -> None:
    for case in cases:
        for section in case.clusters():
            a, b = _pair(case, section)
            kept, warnings = _validate(case, section, [_edge(case, a, b, "contrasts"), _edge(case, b, a, "same_approach")])
            assert [edge.relation for edge in kept] == ["contrasts"] and "already given" in warnings[0]
    case = next(case for case in cases if any(len(s.paper_ids) >= 3 for s in case.clusters()))
    section = next(s for s in case.clusters() if len(s.paper_ids) >= 3)
    ids = section.paper_ids
    edges = [_edge(case, ids[0], ids[1]), _edge(case, ids[0], ids[2]), _edge(case, ids[1], ids[2])]
    kept, warnings = _validate(case, section, edges, max_edges=2)
    assert len(kept) == 2 and "kept the first 2" in warnings[-1]
    assert [(e.a_paper_id, e.b_paper_id) for e in kept] == [(ids[0], ids[1]), (ids[0], ids[2])]


# --- grouping -----------------------------------------------------------------------------------------------------------
def _cluster_with(cases, size: int):
    for case in cases:
        for section in case.clusters():
            if len(section.paper_ids) >= size:
                return case, section
    pytest.skip(f"no cluster of {size} papers in the dev targets")


def test_connected_papers_of_one_relation_form_one_group_with_the_evidence_units(cases) -> None:
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    kept, _ = _validate(case, section, [_edge(case, ids[0], ids[1]), _edge(case, ids[1], ids[2])])
    draft, warnings = edges_to_group_draft(kept)
    assert warnings == [] and len(draft.groups) == 1
    group = draft.groups[0]
    assert group.kind == EDGE_KIND["same_approach"] and group.point
    assert group.unit_ids == sorted(case.first_unit(paper_id) for paper_id in ids[:3])


def test_a_group_never_passes_the_paper_bound_and_relations_make_separate_groups(cases) -> None:
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    kept, _ = _validate(case, section, [_edge(case, ids[0], ids[1]), _edge(case, ids[1], ids[2])])
    draft, warnings = edges_to_group_draft(kept, max_papers=2)
    assert len(draft.groups) == 1 and len(draft.groups[0].unit_ids) == 2 and "one edge skipped" in warnings[0]

    kept, _ = _validate(case, section, [_edge(case, ids[0], ids[1], "contrasts"), _edge(case, ids[1], ids[2], "same_approach")])
    draft, _ = edges_to_group_draft(kept)
    assert [group.kind for group in draft.groups] == ["common_approach", "contrast"]  # EDGE_KIND order


def test_edge_groups_pass_the_group_plan_repair(cases) -> None:
    for case in cases:
        edges = []
        for section in case.clusters():
            a, b = _pair(case, section)
            kept, _ = _validate(case, section, [_edge(case, a, b)])
            edges.extend(kept)
        draft, _ = edges_to_group_draft(edges)
        rank = {paper.id: position for position, paper in enumerate(case.papers)}
        items, warnings = repair_group_plan(draft, case.paper_of_number, rank, groups_per_paper=2)
        assert len(items) == len(draft.groups) == len(edges) and warnings == []
        assert all(len(item.paper_ids) == 2 and item.kind == "common_approach" for item in items)


# --- the planner --------------------------------------------------------------------------------------------------------
def _scripted(case: Case, calls: list[str], relation: str = "same_approach"):
    """Answers each cluster prompt with one edge between the first two papers of the cluster; a prompt the planner
    builds differently from `render_edge_prompt` raises KeyError."""
    answers: dict[str, EdgesDraft] = {}
    for section in case.clusters():
        cards = build_edge_cards(case.section_cards(section))
        topic = f"{section.name} - {section.definition}"
        prompt = render_edge_prompt(QUESTION, topic, cards, EDGE_MAX_PER_PAPER * len(section.paper_ids))
        answers[prompt] = EdgesDraft(edges=[_edge(case, section.paper_ids[0], section.paper_ids[1], relation)])

    def extract(prompt: str) -> EdgesDraft:
        calls.append(prompt)
        return answers[prompt]

    return extract


def test_the_planner_makes_one_call_per_cluster_and_feeds_plan_group_items(cases) -> None:
    for case in cases:
        calls: list[str] = []
        log: list[dict] = []
        settings = Settings().model_copy(update={"group_plan_cache_path": None, "edge_mode": "v2"})
        planner = edge_planner(case.papers, case.outline, settings, extractor=_scripted(case, calls), log=log)
        rank = {paper.id: position for position, paper in enumerate(case.papers)}
        items, cards, _, paper_of_number, warnings = plan_group_items(
            QUESTION, case.papers, case.units, settings, 2, rank, planner=planner, outline=case.outline
        )
        assert len(calls) == len(case.clusters())
        assert [entry["edges"] for entry in log] == [1] * len(case.clusters())
        groups = [item for item in items if item.kind != "single"]
        assert len(groups) == len(case.clusters())
        covered = {paper_id for item in items for paper_id in item.paper_ids}
        assert covered == {case.paper_of_label[card["label"]] for card in cards}  # a paper outside every edge is a single sentence


def test_the_planner_needs_the_outline_section_on_the_cards(cases) -> None:
    case = cases[0]
    settings = Settings().model_copy(update={"group_plan_cache_path": None})
    planner = edge_planner(case.papers, case.outline, settings, extractor=lambda prompt: EdgesDraft(edges=[]))
    plain_cards, _, _ = build_unit_cards(case.papers, case.units)
    with pytest.raises(ValueError, match="outline section"):
        planner(QUESTION, plain_cards)


def test_an_unreadable_answer_is_asked_again_once_and_then_raises(cases) -> None:
    case = cases[0]
    settings = Settings().model_copy(update={"group_plan_cache_path": None})
    calls: list[str] = []

    def flaky(prompt: str) -> EdgesDraft:
        calls.append(prompt)
        if len(calls) == 1:
            raise ValueError("not JSON")
        return EdgesDraft(edges=[])

    edge_planner(case.papers, case.outline, settings, extractor=flaky)(QUESTION, case.cards)
    assert len(calls) == len(case.clusters()) + 1  # one repeat, for the first cluster only

    def broken(prompt: str) -> EdgesDraft:
        calls.append(prompt)
        raise ValueError("not JSON")

    calls.clear()
    with pytest.raises(ValueError, match="not JSON"):
        edge_planner(case.papers, case.outline, settings, extractor=broken)(QUESTION, case.cards)
    assert len(calls) == EDGE_PLAN_ATTEMPTS


def test_a_cached_answer_is_not_asked_again(cases, tmp_path) -> None:
    case = cases[0]
    settings = Settings().model_copy(update={"group_plan_cache_path": None, "edge_mode": "v2"})
    cache = str(tmp_path / "edges.json")
    calls: list[str] = []
    first = edge_planner(case.papers, case.outline, settings, extractor=_scripted(case, calls), cache_path=cache)(
        QUESTION, case.cards
    )
    asked = len(calls)
    assert asked == len(case.clusters())

    def forbidden(prompt: str) -> EdgesDraft:
        raise AssertionError("the cache should answer")

    second = edge_planner(case.papers, case.outline, settings, extractor=forbidden, cache_path=cache)(QUESTION, case.cards)
    assert second == first and isinstance(first, GroupPlanDraft)


# --- wiring: the group-plan writer takes its planner from the setting ---------------------------------------------------
def test_the_group_plan_writer_uses_the_edge_planner_when_the_setting_says_so(cases, tmp_path) -> None:
    from app.services.edge_plan import EDGE_PLAN_PROMPT_VERSION, _cache_key, _store_cached
    from app.services.pipeline import write_group_plan_draft

    case = cases[0]
    settings = Settings().model_copy(
        update={
            "writer_mode": "groups",
            "edge_mode": "v2",
            "group_plan_source": "edges",
            "edge_plan_cache_path": str(tmp_path / "edges.json"),
            "group_plan_cache_path": str(tmp_path / "plans.json"),
        }
    )
    model = settings.group_plan_model or settings.llm_model
    for section in case.clusters():  # the answers the cache serves: the prompts are the ones the planner builds
        cards = build_edge_cards(case.section_cards(section))
        prompt = render_edge_prompt(QUESTION, f"{section.name} - {section.definition}", cards, EDGE_MAX_PER_PAPER * len(cards))
        draft = EdgesDraft(edges=[_edge(case, section.paper_ids[0], section.paper_ids[1])])
        _store_cached(settings.edge_plan_cache_path, _cache_key(model, prompt), model, draft)

    written: list[str] = []

    def writer(prompt: str) -> str:
        written.append(prompt)
        return json.dumps({"sections": []})

    try:
        draft = write_group_plan_draft(QUESTION, case.outline, case.papers, case.units, [], [], settings, writer=writer)
    except ValueError:
        draft = None  # an empty writer answer may be unusable; the plan the writer received is what is checked below
    assert written, "the writer was never called"
    assert '"kind": "common_approach"' in written[0]
    assert not Path(settings.group_plan_cache_path).exists()  # the LLM-plan cache is not used for edge plans
    if draft is not None:
        assert draft.diagnostics["group_plan_source"] == "edges"
        assert draft.diagnostics["edge_plan_prompt_version"] == EDGE_PLAN_PROMPT_VERSION
        assert len(draft.diagnostics["edge_plan"]) == len(case.clusters())


def test_a_draft_computed_ahead_gives_the_writer_the_same_plan_as_the_inline_planner(cases) -> None:
    """The pipeline runs the edge calls in its own step (P3) and hands the writer step the finished draft."""
    from app.services.pipeline import write_group_plan_draft

    case = cases[0]
    settings = Settings().model_copy(update={"group_plan_source": "edges", "group_plan_cache_path": None, "edge_mode": "v2"})
    calls: list[str] = []
    planner = edge_planner(case.papers, case.outline, settings, extractor=_scripted(case, calls))
    cards, _, _ = build_unit_cards(case.papers, case.units, case.outline, None)
    ahead = planner(QUESTION, cards)
    asked = len(calls)

    def writer_prompt(given_planner) -> str:
        prompts: list[str] = []

        def writer(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"sections": []})

        try:
            write_group_plan_draft(QUESTION, case.outline, case.papers, case.units, [], [], settings, planner=given_planner, writer=writer)
        except ValueError:
            pass  # an empty writer answer may be unusable; the plan the writer received is what is compared
        return prompts[0]

    from_draft = writer_prompt(lambda _question, _cards: ahead)
    assert len(calls) == asked  # the writer step asked nothing more
    assert from_draft == writer_prompt(planner)


def test_a_cached_group_plan_never_replaces_the_edge_draft_the_writer_is_given(cases, tmp_path) -> None:
    """The group-plan cache key holds neither the edges nor `EDGE_MODE`: with the cache on, a stale plan of the old LLM
    planner used to win over the draft the P3 step computed (every five-label run then wrote the same sentences)."""
    from app.models import GroupPlanDraft, GroupPlanItemDraft
    from app.services.group_plan import _cache_key, _store_cached_draft
    from app.services.pipeline import write_group_plan_draft

    case, section = _cluster_with(cases, 2)
    cache = str(tmp_path / "group_plans.json")
    settings = Settings().model_copy(update={"group_plan_source": "edges", "group_plan_cache_path": cache, "edge_mode": "5l-b"})
    cards, _, _ = build_unit_cards(case.papers, case.units, case.outline, None)
    a, b = section.paper_ids[:2]
    stale = GroupPlanDraft(groups=[GroupPlanItemDraft(kind="contrast", point="STALE CACHED PLAN", unit_ids=[case.first_unit(a), case.first_unit(b)])])
    _store_cached_draft(cache, _cache_key(QUESTION, settings.group_plan_model or settings.llm_model, cards, 2, "before"), QUESTION, "m", stale)
    fresh = GroupPlanDraft(groups=[GroupPlanItemDraft(kind="same_problem", point="FRESH EDGE PLAN", unit_ids=[case.first_unit(a), case.first_unit(b)])])
    prompts: list[str] = []

    def writer(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"sections": []})

    try:
        write_group_plan_draft(QUESTION, case.outline, case.papers, case.units, [], [], settings, planner=lambda _q, _c: fresh, writer=writer)
    except ValueError:
        pass  # an empty writer answer may be unusable; the plan the writer received is what is checked
    assert "FRESH EDGE PLAN" in prompts[0] and "STALE CACHED PLAN" not in prompts[0]


def test_shared_point_edges_become_same_problem_groups_ordered_before_contrasts(cases) -> None:
    from app.models import GROUP_PLAN_KINDS

    assert set(EDGE_KIND.values()) <= set(GROUP_PLAN_KINDS)
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    kept, warnings = _validate(
        case, section, [_edge(case, ids[0], ids[1], "contrasts"), _edge(case, ids[1], ids[2], "shared_point")]
    )
    assert warnings == [] and {edge.relation for edge in kept} == {"contrasts", "shared_point"}
    draft, _ = edges_to_group_draft(kept)
    assert [group.kind for group in draft.groups] == ["same_problem", "contrast"]
    assert all(group.point for group in draft.groups)


# --- the five-label modes (`edge_mode` 5l-a and 5l-b) -------------------------------------------------------------------
def _validate_mode(case: Case, section, edges: list[EdgeDraft], mode: str, max_edges: int = 99):
    labels = {card["label"]: case.paper_of_label[card["label"]] for card in case.section_cards(section)}
    return validate_edges(EdgesDraft(edges=edges), labels, case.paper_of_number, case.years, max_edges, mode)


def _units_of_paper(case: Case) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for number, owner in case.paper_of_number.items():
        result.setdefault(owner, []).append(number)
    return result


def test_the_two_five_label_prompts_differ_only_in_the_output_format_and_the_example_answers(cases) -> None:
    from app.services.edge_plan import _EVIDENCE_FIELDS, OUTPUT_FORMAT_5L_A, OUTPUT_FORMAT_5L_B

    case = cases[0]
    section = case.clusters()[0]
    cards = build_edge_cards(case.section_cards(section))
    prompt_a = render_edge_prompt(QUESTION, section.name, cards, 6, "5l-a")
    prompt_b = render_edge_prompt(QUESTION, section.name, cards, 6, "5l-b")
    for prompt in (prompt_a, prompt_b):
        assert "<<" not in prompt and ">>" not in prompt
        assert all(f'"{relation}"' in prompt for relation in ("conflict", "builds_on", "support", "alternative"))
        for card in cards:
            for sentence in card["sentences"]:  # the input shows numbered sentences in both branches
                assert json.dumps(sentence["text"], ensure_ascii=False)[1:-1] in prompt
    assert "a_sentence" in prompt_a and "a_sentence" not in prompt_b
    assert _EVIDENCE_FIELDS.sub("", prompt_a).replace(OUTPUT_FORMAT_5L_A, OUTPUT_FORMAT_5L_B) == prompt_b
    assert "contrasts" not in prompt_a and "shared_point" not in prompt_a  # no v2 relation name


def test_relation_names_belong_to_their_mode(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    assert _validate_mode(case, section, [_edge(case, a, b, "conflict")], "5l-a")[0][0].relation == "conflict"
    kept, warnings = _validate_mode(case, section, [_edge(case, a, b, "contrasts")], "5l-a")
    assert kept == [] and "unknown relation" in warnings[0]
    kept, warnings = _validate_mode(case, section, [_edge(case, a, b, "conflict")], "v2")
    assert kept == [] and "unknown relation" in warnings[0]


def test_a_pair_keeps_the_relation_of_highest_priority_in_the_five_label_modes(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    kept, warnings = _validate_mode(
        case, section, [_edge(case, a, b, "alternative"), _edge(case, a, b, "support")], "5l-a"
    )
    assert [edge.relation for edge in kept] == ["support"] and "replaced by support" in warnings[0]
    kept, warnings = _validate_mode(
        case, section, [_edge(case, a, b, "support"), _edge(case, a, b, "alternative")], "5l-a"
    )
    assert [edge.relation for edge in kept] == ["support"] and "already given" in warnings[0]
    kept, _ = _validate_mode(case, section, [_edge(case, a, b, "contrasts"), _edge(case, a, b, "same_approach")], "v2")
    assert [edge.relation for edge in kept] == ["contrasts"]  # v2: the first relation wins


def test_evidence_is_required_in_5l_a_and_not_asked_in_5l_b(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    bare = EdgeDraft(a=case.label_of[a], b=case.label_of[b], relation="support")
    kept, warnings = _validate_mode(case, section, [bare], "5l-a")
    assert kept == [] and "sentence number" in warnings[0]
    kept, warnings = _validate_mode(case, section, [bare], "5l-b")
    assert warnings == [] and (kept[0].a_unit, kept[0].b_unit) == (None, None)
    # a number given in 5l-b is ignored: the edge keeps no unit
    kept, _ = _validate_mode(case, section, [_edge(case, a, b, "support")], "5l-b")
    assert (kept[0].a_unit, kept[0].b_unit) == (None, None)


def test_five_label_groups_follow_priority_and_pair_relations_are_not_transitive(cases) -> None:
    from app.models import GROUP_PLAN_KINDS
    from app.services.edge_plan import EDGE_KIND_5L

    assert set(EDGE_KIND_5L.values()) <= set(GROUP_PLAN_KINDS)
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    edges = [
        _edge(case, ids[0], ids[1], "alternative"),
        _edge(case, ids[1], ids[2], "alternative"),
        _edge(case, ids[0], ids[2], "conflict"),
    ]
    kept, _ = _validate_mode(case, section, edges, "5l-a")
    draft, warnings = edges_to_group_draft(kept, mode="5l-a")
    assert warnings == [] and [group.kind for group in draft.groups] == ["contrast", "same_problem"]
    assert draft.groups[0].unit_ids == sorted(case.first_unit(paper_id) for paper_id in (ids[0], ids[2]))
    assert draft.groups[1].unit_ids == sorted(case.first_unit(paper_id) for paper_id in ids[:3])  # alternative: connected
    assert all(group.point for group in draft.groups)

    chain = [_edge(case, ids[0], ids[1], "builds_on"), _edge(case, ids[1], ids[2], "builds_on")]
    kept, _ = _validate_mode(case, section, chain, "5l-a")
    draft, _ = edges_to_group_draft(kept, mode="5l-a")
    assert [group.kind for group in draft.groups] == ["extension", "extension"]  # one group per edge


def test_an_alternative_group_stops_at_its_own_paper_bound(cases, monkeypatch) -> None:
    import app.services.edge_plan as edge_plan

    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    edges = [_edge(case, ids[0], ids[1], "alternative"), _edge(case, ids[1], ids[2], "alternative")]
    kept, _ = _validate_mode(case, section, edges, "5l-a")
    monkeypatch.setitem(edge_plan.EDGE_MAX_GROUP_5L, "alternative", 2)
    draft, warnings = edges_to_group_draft(kept, mode="5l-a")
    assert len(draft.groups) == 1 and "one edge skipped" in warnings[0]


def test_5l_b_groups_hand_the_writer_every_unit_of_their_papers_and_papers_may_repeat(cases) -> None:
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    kept, _ = _validate_mode(
        case, section, [_edge(case, ids[0], ids[1], "support"), _edge(case, ids[1], ids[2], "alternative")], "5l-b"
    )
    units = _units_of_paper(case)
    draft, warnings = edges_to_group_draft(kept, mode="5l-b", units_of_paper=units)
    assert warnings == [] and [group.kind for group in draft.groups] == ["common_approach", "same_problem"]
    assert draft.groups[0].unit_ids == sorted(units[ids[0]] + units[ids[1]])
    assert draft.groups[1].unit_ids == sorted(units[ids[1]] + units[ids[2]])
    with pytest.raises(ValueError):
        edges_to_group_draft(kept, mode="5l-b")  # an edge without evidence needs the units of its papers

    rank = {paper.id: position for position, paper in enumerate(case.papers)}
    shared, shared_warnings = repair_group_plan(draft, case.paper_of_number, rank, groups_per_paper=2, share_units=True)
    assert len(shared) == 2 and shared_warnings == []
    assert ids[1] in shared[0].paper_ids and ids[1] in shared[1].paper_ids
    alone, alone_warnings = repair_group_plan(draft, case.paper_of_number, rank, groups_per_paper=2)
    assert len(alone) == 1 and any("dissolved" in warning for warning in alone_warnings)  # the default: a unit joins one group


def test_the_planner_in_5l_b_mode_asks_for_relations_only_and_feeds_the_writer_whole_abstracts(cases) -> None:
    case, section = _cluster_with(cases, 2)
    settings = Settings().model_copy(update={"group_plan_cache_path": None, "edge_mode": "5l-b"})
    a, b = section.paper_ids[:2]
    calls: list[str] = []
    topic = f"{section.name} - {section.definition}"

    def extract(prompt: str) -> EdgesDraft:
        calls.append(prompt)
        if f"Topic: {topic}" in prompt:
            return EdgesDraft(edges=[EdgeDraft(a=case.label_of[a], b=case.label_of[b], relation="alternative")])
        return EdgesDraft(edges=[])

    log: list[dict] = []
    planner = edge_planner(case.papers, case.outline, settings, extractor=extract, log=log)
    rank = {paper.id: position for position, paper in enumerate(case.papers)}
    items, _, _, paper_of_number, _ = plan_group_items(
        QUESTION, case.papers, case.units, settings, 2, rank, planner=planner, outline=case.outline
    )
    assert len(calls) == len(case.clusters()) and all("a_sentence" not in call for call in calls)
    group = next(item for item in items if item.kind == "same_problem" and set(item.paper_ids) == {a, b})
    assert set(group.unit_numbers) == {n for n, owner in paper_of_number.items() if owner in (a, b)}
