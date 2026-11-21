from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.config import Settings
from app.models import RELATIONS, EdgeDraft, EdgesDraft, GroupPlanDraft, Outline, Paper, ResearchReport
from app.services.edge_plan import (
    EDGE_MAX_PER_PAPER,
    EDGE_PLAN_ATTEMPTS,
    build_edge_cards,
    cluster_planner,
    edge_planner,
    edges_to_group_draft,
    flat_planner,
    render_edge_prompt,
    report_edges,
    validate_edges,
)
from app.services.group_plan import MAX_PAPERS_PER_GROUP, build_unit_cards, plan_group_items, repair_group_plan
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


def _edge(case: Case, a_paper: str, b_paper: str, relation: str = "support", **override) -> EdgeDraft:
    fields = {
        "a": case.label_of[a_paper],
        "b": case.label_of[b_paper],
        "relation": relation,
        "a_sentences": [case.first_unit(a_paper)],
        "b_sentences": [case.first_unit(b_paper)],
    }
    fields.update(override)
    return EdgeDraft(**fields)


def _validate(case: Case, section, edges: list[EdgeDraft], max_edges: int = 99):
    labels = {card["label"]: case.paper_of_label[card["label"]] for card in case.section_cards(section)}
    return validate_edges(EdgesDraft(edges=edges), labels, case.paper_of_number, case.years, max_edges)


# --- the draft types --------------------------------------------------------------------------------------------------
def test_edge_draft_accepts_a_bare_list_and_integer_labels() -> None:
    draft = EdgesDraft.model_validate([{"a": 3, "b": "R4", "relation": "conflict", "a_sentence": 1, "b_sentence": 2}])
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
            kept, warnings = _validate(case, section, [_edge(case, high, low, "conflict")])
            assert warnings == []
            assert (kept[0].a_paper_id, kept[0].b_paper_id) == (low, high)
            assert (kept[0].a_units, kept[0].b_units) == ([case.first_unit(low)], [case.first_unit(high)])


def _units_of(case: Case, paper_id: str) -> list[int]:
    return sorted(number for number, owner in case.paper_of_number.items() if owner == paper_id)


def test_an_end_may_cite_up_to_four_sentences_without_adjacency_and_the_rest_is_cut(cases) -> None:
    case = next(c for c in cases if any(len(_units_of(c, p)) >= 5 for s in c.clusters() for p in s.paper_ids[:2]))
    section = next(s for s in case.clusters() if any(len(_units_of(case, p)) >= 5 for p in s.paper_ids[:2]))
    a, b = next((x, y) for x, y in ((_pair(case, section)), _pair(case, section)[::-1]) if len(_units_of(case, x)) >= 5)
    a_all, b_all = _units_of(case, a), _units_of(case, b)
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentences=a_all[:4][::-1] + a_all[:1], b_sentences=b_all[:1])])
    assert warnings == []
    assert kept[0].a_units == a_all[:4]  # ascending, no repeats
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentences=a_all[:5], b_sentences=b_all[:1])])
    assert kept[0].a_units == a_all[:4] and "kept the first 4" in warnings[0]
    kept, _ = _validate(case, section, [_edge(case, a, b, a_sentences=[a_all[0], a_all[2]], b_sentences=b_all[::2][:4])])
    assert kept[0].a_units == [a_all[0], a_all[2]]  # a gap is allowed


def test_a_wrong_number_is_left_out_and_an_end_without_a_valid_number_drops_the_edge(cases) -> None:
    case = cases[0]
    section = case.clusters()[0]
    a, b = _pair(case, section)
    own, other = case.first_unit(a), case.first_unit(b)
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentences=[own, other, 10_000])])
    assert kept[0].a_units == [own] and "left out" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentences=[])])
    assert kept == [] and "no valid sentence number" in warnings[-1]


def test_an_edge_draft_still_reads_the_single_sentence_shape() -> None:
    draft = EdgesDraft.model_validate([{"a": "R1", "b": "R2", "relation": "support", "a_sentence": 4, "b_sentence": 9}])
    assert (draft.edges[0].a_sentences, draft.edges[0].b_sentences) == ([4], [9])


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
    kept, warnings = _validate(case, section, [_edge(case, a, b, a_sentences=[case.first_unit(b)])])  # a sentence of the other paper
    assert kept == [] and "sentence number" in warnings[0]
    kept, warnings = _validate(case, section, [_edge(case, a, b, b_sentences=[10_000])])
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
        case, section, [_edge(case, a, b, " Support ", a=case.label_of[a].lower(), b=f" {case.label_of[b]} ")]
    )
    assert warnings == [] and kept[0].relation == "support"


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
            kept, warnings = _validate(case, section, [_edge(case, a, b, "conflict"), _edge(case, b, a, "support")])
            assert [edge.relation for edge in kept] == ["conflict"] and "already given" in warnings[0]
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
    assert group.kind == "support" and group.point
    assert group.unit_ids == sorted(case.first_unit(paper_id) for paper_id in ids[:3])


def test_a_group_never_passes_the_paper_bound_and_relations_make_separate_groups(cases) -> None:
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    kept, _ = _validate(case, section, [_edge(case, ids[0], ids[1]), _edge(case, ids[1], ids[2])])
    draft, warnings = edges_to_group_draft(kept, max_papers=2)
    assert len(draft.groups) == 1 and len(draft.groups[0].unit_ids) == 2 and "one edge skipped" in warnings[0]

    kept, _ = _validate(case, section, [_edge(case, ids[0], ids[1], "conflict"), _edge(case, ids[1], ids[2], "support")])
    draft, _ = edges_to_group_draft(kept)
    assert [group.kind for group in draft.groups] == ["conflict", "support"]  # priority order of RELATIONS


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
        assert all(len(item.paper_ids) == 2 and item.kind == "support" for item in items)


# --- the planner --------------------------------------------------------------------------------------------------------
def _scripted(case: Case, calls: list[str], relation: str = "support"):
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
        settings = Settings()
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
    settings = Settings()
    planner = edge_planner(case.papers, case.outline, settings, extractor=lambda prompt: EdgesDraft(edges=[]))
    plain_cards, _, _ = build_unit_cards(case.papers, case.units)
    with pytest.raises(ValueError, match="outline section"):
        planner(QUESTION, plain_cards)


def test_an_unreadable_answer_is_asked_again_once_and_then_raises(cases) -> None:
    case = cases[0]
    settings = Settings()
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
    settings = Settings()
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


# --- wiring: the group-plan writer takes the edge planner by default ---------------------------------------------------
def test_the_group_plan_writer_uses_the_edge_planner_by_default(cases, tmp_path) -> None:
    from app.services.edge_plan import EDGE_PROMPT_VERSION, _cache_key, _store_cached
    from app.services.pipeline import write_group_plan_draft

    case = cases[0]
    settings = Settings().model_copy(
        update={
            "edge_plan_cache_path": str(tmp_path / "edges.json"),
        }
    )
    model = settings.group_plan_model or settings.llm_model
    for section in case.clusters():  # the answers the cache serves: the prompts are the ones the planner builds
        cards = build_edge_cards(case.section_cards(section))
        prompt = render_edge_prompt(QUESTION, f"{section.name} - {section.definition}", cards, EDGE_MAX_PER_PAPER * len(cards))
        draft = EdgesDraft(edges=[_edge(case, section.paper_ids[0], section.paper_ids[1])])
        _store_cached(settings.edge_plan_cache_path, _cache_key(model, prompt, EDGE_PROMPT_VERSION), model, draft, EDGE_PROMPT_VERSION)

    written: list[str] = []

    def writer(prompt: str) -> str:
        written.append(prompt)
        return json.dumps({"sections": []})

    try:
        draft = write_group_plan_draft(QUESTION, case.outline, case.papers, case.units, settings=settings, writer=writer)
    except ValueError:
        draft = None  # an empty writer answer may be unusable; the plan the writer received is what is checked below
    assert written, "the writer was never called"
    assert '"kind": "support"' in written[0]
    if draft is not None:
        assert draft.diagnostics["edge_plan_prompt_version"] == EDGE_PROMPT_VERSION
        assert len(draft.diagnostics["edge_plan"]) == len(case.clusters())


def test_a_draft_computed_ahead_gives_the_writer_the_same_plan_as_the_inline_planner(cases) -> None:
    """The pipeline runs the edge calls in its own step (P3) and hands the writer step the finished draft."""
    from app.services.pipeline import write_group_plan_draft

    case = cases[0]
    settings = Settings()
    calls: list[str] = []
    planner = edge_planner(case.papers, case.outline, settings, extractor=_scripted(case, calls))
    cards, _, _ = build_unit_cards(case.papers, case.units, case.outline)
    ahead = planner(QUESTION, cards)
    asked = len(calls)

    def writer_prompt(given_planner) -> str:
        prompts: list[str] = []

        def writer(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"sections": []})

        try:
            write_group_plan_draft(QUESTION, case.outline, case.papers, case.units, settings=settings, planner=given_planner, writer=writer)
        except ValueError:
            pass  # an empty writer answer may be unusable; the plan the writer received is what is compared
        return prompts[0]

    from_draft = writer_prompt(lambda _question, _cards: ahead)
    assert len(calls) == asked  # the writer step asked nothing more
    assert from_draft == writer_prompt(planner)


# --- the five-label edge step (prompt version 5l-a; the validator also takes sets of up to 4 sentences, DEC-ARCH-38) -------------------------------------------------------------------
def _validate_edges(case: Case, section, edges: list[EdgeDraft], max_edges: int = 99):
    labels = {card["label"]: case.paper_of_label[card["label"]] for card in case.section_cards(section)}
    return validate_edges(EdgesDraft(edges=edges), labels, case.paper_of_number, case.years, max_edges)


def test_the_five_label_prompt_asks_for_the_evidence_sentences(cases) -> None:
    case = cases[0]
    section = case.clusters()[0]
    cards = build_edge_cards(case.section_cards(section))
    prompt = render_edge_prompt(QUESTION, section.name, cards, 6)
    assert "<<" not in prompt and ">>" not in prompt
    assert all(f'"{relation}"' in prompt for relation in ("conflict", "builds_on", "support", "alternative"))
    for card in cards:
        for sentence in card["sentences"]:  # the input shows the numbered sentences
            assert json.dumps(sentence["text"], ensure_ascii=False)[1:-1] in prompt
    assert "a_sentence" in prompt and "b_sentence" in prompt
    assert "contrasts" not in prompt and "shared_point" not in prompt  # no v2 relation name


def test_only_the_four_relations_are_known(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    for relation in RELATIONS:
        kept, warnings = _validate_edges(case, section, [_edge(case, a, b, relation)])
        assert warnings == [] and kept[0].relation == relation
    for retired in ("contrasts", "same_approach", "shared_point"):  # the names of the retired four-relation prompt
        kept, warnings = _validate_edges(case, section, [_edge(case, a, b, retired)])
        assert kept == [] and "unknown relation" in warnings[0]


def test_a_pair_keeps_the_relation_of_highest_priority(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    kept, warnings = _validate_edges(
        case, section, [_edge(case, a, b, "alternative"), _edge(case, a, b, "support")]
    )
    assert [edge.relation for edge in kept] == ["support"] and "replaced by support" in warnings[0]
    kept, warnings = _validate_edges(
        case, section, [_edge(case, a, b, "support"), _edge(case, a, b, "alternative")]
    )
    assert [edge.relation for edge in kept] == ["support"] and "already given" in warnings[0]


def test_evidence_is_required(cases) -> None:
    case, section = _cluster_with(cases, 2)
    a, b = section.paper_ids[:2]
    bare = EdgeDraft(a=case.label_of[a], b=case.label_of[b], relation="support")
    kept, warnings = _validate_edges(case, section, [bare])
    assert kept == [] and "sentence number" in warnings[0]


def test_five_label_groups_follow_priority_and_pair_relations_are_not_transitive(cases) -> None:
    from app.models import GROUP_PLAN_KINDS

    assert set(RELATIONS) <= set(GROUP_PLAN_KINDS)
    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    edges = [
        _edge(case, ids[0], ids[1], "alternative"),
        _edge(case, ids[1], ids[2], "alternative"),
        _edge(case, ids[0], ids[2], "conflict"),
    ]
    kept, _ = _validate_edges(case, section, edges)
    draft, warnings = edges_to_group_draft(kept)
    assert warnings == [] and [group.kind for group in draft.groups] == ["conflict", "alternative"]
    assert draft.groups[0].unit_ids == sorted(case.first_unit(paper_id) for paper_id in (ids[0], ids[2]))
    assert draft.groups[1].unit_ids == sorted(case.first_unit(paper_id) for paper_id in ids[:3])  # alternative: connected
    assert all(group.point for group in draft.groups)

    chain = [_edge(case, ids[0], ids[1], "builds_on"), _edge(case, ids[1], ids[2], "builds_on")]
    kept, _ = _validate_edges(case, section, chain)
    draft, _ = edges_to_group_draft(kept)
    assert [group.kind for group in draft.groups] == ["builds_on", "builds_on"]  # one group per edge


def test_an_alternative_group_stops_at_its_own_paper_bound(cases, monkeypatch) -> None:
    import app.services.edge_plan as edge_plan

    case, section = _cluster_with(cases, 3)
    ids = section.paper_ids
    edges = [_edge(case, ids[0], ids[1], "alternative"), _edge(case, ids[1], ids[2], "alternative")]
    kept, _ = _validate_edges(case, section, edges)
    monkeypatch.setitem(edge_plan.EDGE_MAX_GROUP, "alternative", 2)
    draft, warnings = edges_to_group_draft(kept)
    assert len(draft.groups) == 1 and "one edge skipped" in warnings[0]


# --- the vera-noedges arm: each cluster is one group, no edge call -----------------------------------------------------
def test_the_cluster_planner_makes_one_group_per_cluster_without_any_call(cases) -> None:
    for case in cases:
        draft = cluster_planner()(QUESTION, case.cards)
        expected = sum(-(-len(section.paper_ids) // MAX_PAPERS_PER_GROUP) for section in case.clusters())
        assert len(draft.groups) == expected
        assert all(group.kind == "other" and group.point for group in draft.groups)
        rank = {paper.id: position for position, paper in enumerate(case.papers)}
        items, warnings = repair_group_plan(draft, case.paper_of_number, rank, groups_per_paper=2)
        assert warnings == [] and len(items) == len(draft.groups)
        assert all(2 <= len(item.paper_ids) <= MAX_PAPERS_PER_GROUP for item in items)
        grouped = [paper_id for item in items for paper_id in item.paper_ids]
        assert len(grouped) == len(set(grouped))  # a paper is in one group
        in_clusters = {paper_id for section in case.clusters() for paper_id in section.paper_ids}
        assert set(grouped) <= in_clusters
        # every unit of a grouped paper is given to the writer (nothing selects a sentence without edges)
        owner_units = {n for n, owner in case.paper_of_number.items() if owner in set(grouped)}
        assert {n for item in items for n in item.unit_numbers} == owner_units


def test_the_cluster_planner_feeds_plan_group_items_and_leaves_the_rest_single(cases) -> None:
    for case in cases:
        rank = {paper.id: position for position, paper in enumerate(case.papers)}
        items, cards, _, _, _ = plan_group_items(
            QUESTION, case.papers, case.units, Settings(), 2, rank, planner=cluster_planner(), outline=case.outline
        )
        covered = [paper_id for item in items for paper_id in item.paper_ids]
        assert sorted(covered) == sorted({case.paper_of_label[card["label"]] for card in cards})  # each paper once
        assert all(item.kind in ("other", "single") for item in items)


def test_a_cluster_above_the_bound_is_cut_into_near_equal_chunks(cases) -> None:
    found = False
    for case in cases:
        for section in case.clusters():
            n = len(section.paper_ids)
            if n <= MAX_PAPERS_PER_GROUP:
                continue
            found = True
            cluster_papers = set(section.paper_ids)
            draft = cluster_planner()(QUESTION, case.cards)
            sizes = sorted(
                len({case.paper_of_number[u] for u in group.unit_ids})
                for group in draft.groups
                if {case.paper_of_number[u] for u in group.unit_ids} <= cluster_papers
            )
            assert max(sizes) - min(sizes) <= 1 and max(sizes) <= MAX_PAPERS_PER_GROUP and min(sizes) >= 2
    if not found:
        pytest.skip("no real cluster above the paper bound in this dataset")


def test_the_cluster_planner_needs_the_outline_section_on_the_cards(cases) -> None:
    cards = [{k: v for k, v in card.items() if k != "section"} for card in cases[0].cards]
    with pytest.raises(ValueError):
        cluster_planner()(QUESTION, cards)


def test_the_noedges_pipeline_makes_no_edge_call_and_marks_the_report(cases, monkeypatch) -> None:
    import app.services.pipeline as pipeline_module
    from app.models import RelatedWorkDraft
    from app.services.pipeline import ResearchPipeline

    case = next(c for c in cases if c.clusters())

    def forbidden(*args, **kwargs):
        raise AssertionError("the edge planner must not be built in the vera-noedges arm")

    monkeypatch.setattr(pipeline_module, "edge_planner", forbidden)

    class Search:
        async def run(self, question, limit):
            from app.models import SearchResults

            return SearchResults(papers=case.papers, warnings=[])

    class Artifacts:
        async def store_papers(self, report_id, papers):
            pass

        async def store_report(self, report):
            pass

    class Store:
        def save(self, report):
            self.report = report

    seen: dict = {}

    def writer(question, outline, papers, units, settings=None, planner=None, edge_log=None):
        seen["planner"] = planner
        seen["edge_log"] = edge_log
        draft = planner(question, build_unit_cards(papers, units, outline)[0])
        seen["kinds"] = [group.kind for group in draft.groups]
        return RelatedWorkDraft(markdown="x")

    async def outline_builder(question, papers, units, settings):
        return case.outline

    async def status(event):
        pass

    store = Store()
    pipeline = ResearchPipeline(
        Settings(), search_agent=Search(), artifact_store=Artifacts(), outline_builder=outline_builder,
        group_plan_writer=writer, report_store=store, use_edges=False,
    )
    report = asyncio.run(pipeline.run("id", QUESTION, status, console_log=False))
    assert seen["edge_log"] == [] and set(seen["kinds"]) == {"other"}
    assert report.writer_diagnostics["planner"] == "cluster-groups"
    assert report.edges == []


# --- the edges stored in the report -------------------------------------------------------------------------------------
def test_report_edges_map_unit_numbers_back_to_the_unit_ids_of_their_papers(cases) -> None:
    for case in cases:
        log: list[dict] = []
        edge_planner(case.papers, case.outline, Settings(), extractor=_scripted(case, []), log=log)(QUESTION, case.cards)
        edges = report_edges(log, case.int_map)
        assert len(edges) == sum(entry["edges"] for entry in log if entry["section"] is not None) == len(case.clusters())
        unit_ids = {(unit.paper_id, unit.unit_id) for unit in case.units}
        sections = {section.name for section in case.outline.sections}
        for edge in edges:
            assert edge.relation in RELATIONS and edge.section in sections
            assert edge.a_unit_ids and edge.b_unit_ids
            assert all((edge.a_paper_id, u) in unit_ids for u in edge.a_unit_ids)
            assert all((edge.b_paper_id, u) in unit_ids for u in edge.b_unit_ids)
            assert edge.a_paper_id != edge.b_paper_id


def test_report_edges_ignore_records_without_edges(cases) -> None:
    case = cases[0]
    log = [{"section": None, "papers": [], "edges": 3, "warnings": ["x"]}, {"section": "S", "papers": [], "edges": 0, "pairs": []}]
    assert report_edges(log, case.int_map) == []


def test_a_report_keeps_its_edges_and_an_older_report_without_edges_still_loads(cases) -> None:
    case = cases[0]
    log: list[dict] = []
    edge_planner(case.papers, case.outline, Settings(), extractor=_scripted(case, []), log=log)(QUESTION, case.cards)
    edges = report_edges(log, case.int_map)
    report = ResearchReport(question=QUESTION, papers=case.papers, units=case.units, related_work_markdown="x", edges=edges)
    loaded = ResearchReport.model_validate_json(report.model_dump_json())
    assert loaded.edges == edges and edges
    old = json.loads(report.model_dump_json())
    del old["edges"]
    assert ResearchReport.model_validate(old).edges == []


def test_the_pipeline_stores_the_validated_edges_in_the_report(cases, monkeypatch) -> None:
    import app.services.pipeline as pipeline_module
    from app.models import RelatedWorkDraft
    from app.services.pipeline import ResearchPipeline

    case = next(c for c in cases if c.clusters())
    real_edge_planner = pipeline_module.edge_planner

    def scripted_edge_planner(papers, outline, settings, cache_path=None, log=None):
        return real_edge_planner(papers, outline, settings, extractor=_scripted(case, []), log=log)

    monkeypatch.setattr(pipeline_module, "edge_planner", scripted_edge_planner)

    class Search:
        async def run(self, question, limit):
            from app.models import SearchResults

            return SearchResults(papers=case.papers, warnings=[])

    class Artifacts:
        async def store_papers(self, report_id, papers):
            pass

        async def store_report(self, report):
            pass

    class Store:
        def save(self, report):
            self.report = report

    def writer(question, outline, papers, units, settings=None, planner=None, edge_log=None):
        return RelatedWorkDraft(markdown="x")

    async def outline_builder(question, papers, units, settings):
        return case.outline

    async def status(event):
        pass

    store = Store()
    pipeline = ResearchPipeline(
        Settings(), search_agent=Search(), artifact_store=Artifacts(), outline_builder=outline_builder,
        group_plan_writer=writer, report_store=store,
    )
    report = asyncio.run(pipeline.run("id", QUESTION, status, console_log=False))
    assert len(report.edges) == len(case.clusters())
    assert store.report.edges == report.edges
    assert all(edge.relation == "support" for edge in report.edges)


# --- the vera-nograph arm: no outline, no edges, the papers cut into chunks --------------------------------------------
def test_the_flat_planner_cuts_all_papers_into_chunks_without_an_outline(cases) -> None:
    for case in cases:
        cards, _, paper_of_number = build_unit_cards(case.papers, case.units, None)  # no outline: no section on the cards
        assert all("section" not in card for card in cards)
        draft = flat_planner()(QUESTION, cards)
        expected = -(-len(cards) // MAX_PAPERS_PER_GROUP) if len(cards) >= 2 else 0
        assert len(draft.groups) == expected and all(g.kind == "other" and g.point for g in draft.groups)
        rank = {paper.id: position for position, paper in enumerate(case.papers)}
        items, warnings = repair_group_plan(draft, paper_of_number, rank, groups_per_paper=2)
        assert warnings == [] and len(items) == len(draft.groups)
        grouped = [paper_id for item in items for paper_id in item.paper_ids]
        assert sorted(grouped) == sorted(card_paper for card_paper in {paper_of_number[c["units"][0]["id"]] for c in cards})
        sizes = [len(item.paper_ids) for item in items]
        assert max(sizes) <= MAX_PAPERS_PER_GROUP and max(sizes) - min(sizes) <= 1
        # consecutive papers, in the order they were given
        order = [paper.id for paper in case.papers if paper.id in set(grouped)]
        assert grouped == order


def test_the_nograph_pipeline_builds_no_outline_and_no_edges(cases, monkeypatch) -> None:
    import app.services.pipeline as pipeline_module
    from app.models import RelatedWorkDraft
    from app.services.pipeline import ResearchPipeline

    case = cases[0]

    def forbidden(*args, **kwargs):
        raise AssertionError("the edge planner must not be built in the vera-nograph arm")

    monkeypatch.setattr(pipeline_module, "edge_planner", forbidden)

    class Search:
        async def run(self, question, limit):
            from app.models import SearchResults

            return SearchResults(papers=case.papers, warnings=[])

    class Artifacts:
        async def store_papers(self, report_id, papers):
            pass

        async def store_report(self, report):
            pass

    class Store:
        def save(self, report):
            self.report = report

    seen: dict = {}

    def writer(question, outline, papers, units, settings=None, planner=None, edge_log=None):
        seen["outline"] = outline
        seen["kinds"] = [group.kind for group in planner(question, build_unit_cards(papers, units, outline)[0]).groups]
        return RelatedWorkDraft(markdown="x")

    async def status(event):
        pass

    pipeline = ResearchPipeline(
        Settings(), search_agent=Search(), artifact_store=Artifacts(), group_plan_writer=writer, report_store=Store(),
        use_edges=False, use_outline=False,
    )
    assert pipeline.outline_builder is None
    report = asyncio.run(pipeline.run("id", QUESTION, status, console_log=False))
    assert seen["outline"] is None and set(seen["kinds"]) == {"other"} and report.outline is None and report.edges == []
    assert report.writer_diagnostics["planner"] == "flat-groups"


# --- writer variants and their hints in the arms without edges (DEC-EVAL-36) ---------------------------------------------
def test_the_planners_use_the_hint_they_are_given(cases) -> None:
    from app.services.edge_plan import CLUSTER_POINT, CLUSTER_POINT_NO_RELATION, FLAT_POINT_NO_RELATION

    case = next(c for c in cases if c.clusters())
    assert {g.point for g in cluster_planner()(QUESTION, case.cards).groups} == {CLUSTER_POINT}
    assert {g.point for g in cluster_planner(CLUSTER_POINT_NO_RELATION)(QUESTION, case.cards).groups} == {CLUSTER_POINT_NO_RELATION}
    cards, _, _ = build_unit_cards(case.papers, case.units, None)
    assert {g.point for g in flat_planner()(QUESTION, cards).groups} == {CLUSTER_POINT}
    assert {g.point for g in flat_planner(FLAT_POINT_NO_RELATION)(QUESTION, cards).groups} == {FLAT_POINT_NO_RELATION}


def test_the_writer_variant_reaches_the_writer_and_selects_the_hint_of_its_arm(cases) -> None:
    from app.models import RelatedWorkDraft, SearchResults
    from app.services.edge_plan import CLUSTER_POINT_NO_RELATION, FLAT_POINT_NO_RELATION
    from app.services.pipeline import ResearchPipeline

    case = next(c for c in cases if c.clusters())

    class Search:
        async def run(self, question, limit):
            return SearchResults(papers=case.papers, warnings=[])

    class Artifacts:
        async def store_papers(self, report_id, papers):
            pass

        async def store_report(self, report):
            pass

    class Store:
        def save(self, report):
            self.report = report

    async def outline_builder(question, papers, units, settings):
        return case.outline

    async def status(event):
        pass

    for use_outline, expected_point in ((True, CLUSTER_POINT_NO_RELATION), (False, FLAT_POINT_NO_RELATION)):
        seen: dict = {}

        def writer(question, outline, papers, units, settings=None, planner=None, edge_log=None, writer_variant="v9"):
            seen["variant"] = writer_variant
            draft = planner(question, build_unit_cards(papers, units, outline)[0])
            seen["points"] = {group.point for group in draft.groups}
            return RelatedWorkDraft(markdown="x")

        pipeline = ResearchPipeline(
            Settings(), search_agent=Search(), artifact_store=Artifacts(), outline_builder=outline_builder,
            group_plan_writer=writer, report_store=Store(), use_edges=False, use_outline=use_outline, writer_variant="other-a",
        )
        asyncio.run(pipeline.run("id", QUESTION, status, console_log=False))
        assert seen["variant"] == "other-a" and seen["points"] == {expected_point}
    with pytest.raises(ValueError):
        ResearchPipeline(Settings(), writer_variant="v10")
