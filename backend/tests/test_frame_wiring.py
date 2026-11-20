"""The query frame in the pipeline (DEC-ARCH-37): the model steps Q and A, the aspect text in the P2 naming and P4 writer
prompts, and the arm `vera-q`. Papers, units, outline and query are the saved reports of the real v9 run on the 50
OARelatedWork targets (`data/oarw/test_50/vera-v9-r2.db`, skipped when absent). The model calls are replaced by stubs whose
answers are computed from those real values (no paid call), as in `tests/test_group_plan.py`."""
import asyncio
import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.config import Settings
from app.models import (
    GroupPlanDraft,
    GroupPlanItemDraft,
    OutlineGroupNameDraft,
    OutlineGroupsDraft,
    QueryFrameDraft,
    ResearchReport,
    SearchResults,
)
from app.services import frame_steps
from app.services.frame_steps import FRAME_ATTEMPTS, build_aspect_matrix_step, extract_query_frame
from app.services.group_plan import GROUP_WRITER_PROMPT, GROUP_WRITER_PROMPT_ASPECT, build_unit_cards
from app.services.outline import CLUSTER_OUTLINE_PROMPT, _cluster_cache_key, _group_prompt, build_cluster_outline
from app.services.pipeline import ResearchPipeline, write_group_plan_draft
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.query_frame import K_MAX_ASPECTS, aspects_of_item, build_frame, build_matrix, build_presentation
from app.models import AspectMatrixDraft, MatrixRowDraft
from app.store import SQLiteReportStore
import run_benchmark_pipeline as runner

DB = Path(__file__).resolve().parents[1] / "data" / "oarw" / "test_50" / "vera-v9-r2.db"

pytestmark = pytest.mark.skipif(not DB.exists(), reason="saved v9 reports of the 50 targets are absent")


@pytest.fixture(scope="module")
def report() -> ResearchReport:
    connection = sqlite3.connect(DB)
    try:
        (payload,) = connection.execute("SELECT payload FROM reports").fetchone()
    finally:
        connection.close()
    return ResearchReport.model_validate(json.loads(payload))


def _q_answer(labels: list[str]) -> str:
    return json.dumps({"aspects": labels})


class Stub:
    """Replaces `complete_text` of the frame steps: answers in order and records every prompt."""

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, settings, prompt):
        self.prompts.append(prompt)
        return self.answers[len(self.prompts) - 1] if len(self.prompts) <= len(self.answers) else self.answers[-1]


@pytest.fixture
def stub(monkeypatch):
    def install(*answers):
        stub = Stub(answers)
        monkeypatch.setattr(frame_steps, "complete_text", stub)
        return stub

    return install


def test_frame_is_built_once_and_then_cached(report, stub, tmp_path):
    calls = stub(_q_answer(["topic", "method"]))
    cache = str(tmp_path / "frames.json")
    frame = extract_query_frame(report.question, Settings(llm_api_key="k"), cache)
    assert [a.label for a in frame.aspects] == ["topic", "method"] and frame.prompt_version == "q1-draft"
    again = extract_query_frame(report.question, Settings(llm_api_key="k"), cache)
    assert again == frame and len(calls.prompts) == 1


def test_a_faulty_answer_is_asked_again_with_its_faults(report, stub):
    bad = json.dumps({"aspects": ["topic", " Topic "]})
    calls = stub(bad, _q_answer(["topic"]))
    frame = extract_query_frame(report.question, Settings(llm_api_key="k"))
    assert len(frame.aspects) == 1 and len(calls.prompts) == 2
    assert "### CORRECTION" in calls.prompts[1] and "not distinct" in calls.prompts[1]


def test_two_faulty_answers_raise(report, stub):
    calls = stub("not json at all")
    with pytest.raises(ValueError):
        extract_query_frame(report.question, Settings(llm_api_key="k"))
    assert len(calls.prompts) == FRAME_ATTEMPTS


def test_above_the_cap_one_merge_call_joins_aspects(report, stub):
    many = [f"aspect {i}" for i in range(K_MAX_ASPECTS + 2)]
    calls = stub(_q_answer(many), _q_answer(["merged one", "merged two"]))
    frame = extract_query_frame(report.question, Settings(llm_api_key="k"))
    assert [a.label for a in frame.aspects] == ["merged one", "merged two"] and frame.warnings == []
    assert "merges the aspects" in calls.prompts[1] and frame.prompt_version == "q1-draft+q-merge1-draft"


def test_still_above_the_cap_only_warns_and_nothing_is_cut(report, stub):
    many = [f"aspect {i}" for i in range(K_MAX_ASPECTS + 2)]
    stub(_q_answer(many))
    frame = extract_query_frame(report.question, Settings(llm_api_key="k"))
    assert len(frame.aspects) == K_MAX_ASPECTS + 2 and any("exceed the cap" in w for w in frame.warnings)


def test_a_failed_merge_keeps_the_first_answer_with_a_warning(report, stub):
    many = [f"aspect {i}" for i in range(K_MAX_ASPECTS + 1)]
    stub(_q_answer(many), "no json")
    frame = extract_query_frame(report.question, Settings(llm_api_key="k"))
    assert len(frame.aspects) == K_MAX_ASPECTS + 1 and any("merge failed" in w.lower() for w in frame.warnings)


def _frame(report):
    return build_frame(QueryFrameDraft(aspects=["topic", "method"]))


def test_matrix_step_numbers_units_and_labels_papers(report, stub):
    frame = _frame(report)
    calls = stub(json.dumps({"matrix": [{"aspect": "topic", "units": [1, 2]}, {"aspect": "method", "units": []}]}))
    rows = build_aspect_matrix_step(frame, report.units, report.papers, Settings(llm_api_key="k"))
    assert [r.found for r in rows] == [True, False] and rows[0].units[0].paper_id == report.units[0].paper_id
    first = report.units[0]
    assert f"1. [R1] {first.text}" in calls.prompts[0]


def test_matrix_step_raises_when_a_row_is_missing_twice(report, stub):
    frame = _frame(report)
    calls = stub(json.dumps({"matrix": [{"aspect": "topic", "units": [1]}]}))
    with pytest.raises(ValueError):
        build_aspect_matrix_step(frame, report.units, report.papers, Settings(llm_api_key="k"))
    assert len(calls.prompts) == FRAME_ATTEMPTS


def _matrix(report, papers_ids):
    frame = _frame(report)
    numbers = [next(i for i, u in enumerate(report.units, 1) if u.paper_id == pid) for pid in papers_ids]
    return frame, build_matrix(AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic", units=numbers), MatrixRowDraft(aspect="method")]), frame, report.units)


def test_aspects_of_item_needs_every_paper(report):
    section = report.outline.sections[0]
    one, two = section.paper_ids[0], section.paper_ids[1]
    _, matrix = _matrix(report, [one])
    assert aspects_of_item(matrix, [one]) == ["topic"] and aspects_of_item(matrix, [one, two]) == []
    assert aspects_of_item(matrix, []) == []


# --- P2 naming ---


def test_naming_prompt_gets_the_aspect_block_before_the_stop_condition(report):
    cards = [{"id": 1, "papers": []}]
    plain = _group_prompt(report.question, cards)
    assert plain == CLUSTER_OUTLINE_PROMPT.replace("<<QUESTION>>", report.question).replace("<<GROUPS>>", json.dumps(cards, ensure_ascii=False, indent=2))
    with_aspects = _group_prompt(report.question, cards, None, ["topic", "method"])
    assert "- topic\n- method" in with_aspects and with_aspects.index("### 7b") < with_aspects.index("### 8. STOP CONDITION")
    assert with_aspects.replace(with_aspects[with_aspects.index("### 7b") : with_aspects.index("### 8. STOP")], "") == plain


def test_cache_key_and_version_depend_on_the_aspects(report):
    ids = [p.id for p in report.papers]
    assert _cluster_cache_key("q", "m", ids, []) != _cluster_cache_key("q", "m", ids, [], ["topic"])
    assert _cluster_cache_key("q", "m", ids, [], ["a"]) != _cluster_cache_key("q", "m", ids, [], ["b"])


def test_outline_records_the_aspect_prompt_version(report):
    def namer(question, cards, correction=None):
        return OutlineGroupsDraft(groups=[OutlineGroupNameDraft(id=card["id"], name=f"Group {card['id']}", question="What?") for card in cards])

    settings = Settings(llm_api_key="k").model_copy(update={"outline_cache_path": None})
    with_aspects = asyncio.run(build_cluster_outline(report.question, report.papers, report.units, settings, namer=namer, aspects=["topic"]))
    without = asyncio.run(build_cluster_outline(report.question, report.papers, report.units, settings, namer=namer))
    assert with_aspects.prompt_version == "v1-aspect" and without.prompt_version == "v1"
    assert [s.paper_ids for s in with_aspects.sections] == [s.paper_ids for s in without.sections]  # the grouping is untouched


# --- P4 writer ---


def _planner(report):
    """One group of two papers of the first outline section, over the real cards."""
    first_two = report.outline.sections[0].paper_ids[:2]

    def plan(question, cards):
        by_paper = {report.papers[int(card["label"][1:]) - 1].id: card for card in cards}
        return GroupPlanDraft(groups=[GroupPlanItemDraft(kind="support", point="A point.", unit_ids=[by_paper[pid]["units"][0]["id"] for pid in first_two])])

    return plan, first_two


def _writer(seen):
    def write(prompt):
        seen.append(prompt)
        plan = json.loads(prompt.split("Plan:\n", 1)[1])
        return json.dumps([{"name": e["name"], "sentences": [{"text": " ".join(f"A fact [{p['label']}]." for p in e["papers"]), "unit_ids": [u["id"] for p in e["papers"] for u in p["units"]][:1]}]} for e in plan])

    return write


def test_writer_gets_the_aspect_rule_and_item_aspects_only_with_a_matrix(report):
    planner, first_two = _planner(report)
    settings = Settings(llm_api_key="k")
    seen: list[str] = []
    plain = write_group_plan_draft(report.question, report.outline, report.papers, report.units, settings, planner=planner, writer=_writer(seen))
    assert seen[0].split("### INPUT")[0] == GROUP_WRITER_PROMPT.split("### INPUT")[0] and "7b" not in seen[0]
    assert plain.diagnostics["group_writer_prompt_version"] == "v9" and "item_aspects" not in plain.diagnostics

    _, matrix = _matrix(report, first_two)
    seen.clear()
    aspect = write_group_plan_draft(report.question, report.outline, report.papers, report.units, settings, planner=planner, writer=_writer(seen), matrix=matrix)
    plan = json.loads(seen[0].split("Plan:\n", 1)[1])
    assert seen[0].split("### INPUT")[0] == GROUP_WRITER_PROMPT_ASPECT.split("### INPUT")[0] and "### 7b" in seen[0]
    assert [e.get("aspects") for e in plan if e["kind"] == "support"] == [["topic"]]
    assert all("aspects" not in e for e in plan if e["kind"] != "support")
    assert aspect.diagnostics["group_writer_prompt_version"] == "v9-aspect" and aspect.diagnostics["item_aspects"]


def test_the_v9_prompt_is_unchanged_by_the_aspect_rule():
    assert "### 7b" not in GROUP_WRITER_PROMPT and GROUP_WRITER_PROMPT_ASPECT.replace(GROUP_WRITER_PROMPT_ASPECT[GROUP_WRITER_PROMPT_ASPECT.index("### 7b") : GROUP_WRITER_PROMPT_ASPECT.index("### 8. STOP")], "") == GROUP_WRITER_PROMPT


# --- the pipeline and the arm ---


class _Search:
    def __init__(self, papers):
        self.papers = papers

    async def run(self, question, limit=20):
        return SearchResults(papers=self.papers[:limit])


class _Artifacts:
    async def store_papers(self, *args):
        return None

    async def store_report(self, *args):
        return None


def _pipeline(report, tmp_path, builder_calls, outline_calls, **extra):
    planner, _ = _planner(report)

    async def outline_builder(question, papers, units, settings, **kwargs):
        outline_calls.append(kwargs)
        return report.outline

    def group_writer(*args, **kwargs):
        return write_group_plan_draft(*args, **{**kwargs, "writer": _writer([])})

    settings = Settings(llm_api_key="k", pipeline_log_dir=str(tmp_path / "logs"), frame_cache_path=str(tmp_path / "frames.json"))  # never the real cache
    return ResearchPipeline(
        settings, search_agent=_Search(report.papers), artifact_store=_Artifacts(), outline_builder=outline_builder,
        group_plan_writer=group_writer, report_store=SQLiteReportStore(str(tmp_path / "r.db")), use_edges=False, **extra,
    )


def _run(pipeline, report):
    events: list = []

    async def status(event):
        events.append(event)

    result = asyncio.run(pipeline.run("id-1", report.question, status, saved_extraction=(report.units, [])))
    return result, [e.agent for e in events if e.event == "agent_started"]


class _PresentationStub:
    """Replaces `complete_text` of the presentation steps: a smoothing answer with one text per item of the prompt, a direct
    answer for the direct-answer prompt. Records every prompt."""

    def __init__(self, fail=False):
        self.prompts, self.fail = [], fail

    def __call__(self, settings, prompt):
        self.prompts.append(prompt)
        if self.fail:
            return "not json"
        if "3 to 5 plain sentences" in prompt:
            return json.dumps({"summary": "A plain answer."})
        count = max(int(n) for n in re.findall(r"^(\d+)\. Relation:", prompt, flags=re.M))
        return json.dumps({"items": [{"item": n, "text": f"Smoothed text {n}."} for n in range(1, count + 1)]})


def test_vera_q_runs_the_frame_between_units_and_outline(report, tmp_path, monkeypatch):
    builder_calls, outline_calls = [], []
    model = _PresentationStub()
    monkeypatch.setattr(frame_steps, "complete_text", model)

    def frame_builder(question, units, papers, settings):
        builder_calls.append(question)
        return _matrix_frame(report)

    pipeline = _pipeline(report, tmp_path, builder_calls, outline_calls, use_frame=True, frame_builder=frame_builder)
    result, agents = _run(pipeline, report)
    assert agents == ["SearchAgent", "UnitAgent", "FrameAgent", "OutlineAgent", "EdgeAgent", "WriterAgent"]
    assert outline_calls == [{"aspects": ["topic", "method"]}] and builder_calls == [report.question]
    assert [a.label for a in result.query_frame.aspects] == ["topic", "method"] and result.aspect_matrix
    assert result.presentation is not None and result.writer_diagnostics["frame_prompt_versions"]["a"] == "a0-draft"
    assert result.writer_diagnostics["group_writer_prompt_version"] == "v9-aspect"


def test_the_pipeline_adds_the_direct_answer_and_stores_it(report, tmp_path, monkeypatch):
    model = _PresentationStub()
    monkeypatch.setattr(frame_steps, "complete_text", model)
    pipeline = _pipeline(report, tmp_path, [], [], use_frame=True, frame_builder=lambda q, u, p, s: _matrix_frame(report))
    result, _ = _run(pipeline, report)  # this arm run has no edges (use_edges=False), so there is nothing to smooth
    answer = result.presentation.direct_answer
    assert answer is not None and answer.summary == "A plain answer." and answer.prompt_version == "d5-draft"
    assert result.presentation.smoothed == [] and len(model.prompts) == 1
    stored = SQLiteReportStore(str(tmp_path / "r.db")).get(result.id)
    assert stored.presentation.direct_answer.summary == "A plain answer."


def _report_with_presentation(report):
    frame, matrix = _matrix_frame(report)
    framed = report.model_copy(update={"query_frame": frame, "aspect_matrix": matrix, "warnings": []})
    framed.presentation = build_presentation(framed)
    return framed


def _logger(tmp_path, report):
    return PipelineExecutionLogger(report_id="id-2", question=report.question, log_dir=str(tmp_path / "logs"), console_output=False)


async def _no_status(event):
    return None


def test_smoothing_runs_first_and_the_direct_answer_reads_its_texts(report, tmp_path, monkeypatch):
    model = _PresentationStub()
    monkeypatch.setattr(frame_steps, "complete_text", model)
    framed = _report_with_presentation(report)
    pipeline = _pipeline(report, tmp_path, [], [], use_frame=True)
    asyncio.run(pipeline._add_presentation_texts(framed, _logger(tmp_path, report), _no_status))
    assert framed.presentation.smoothed and all(item.text.startswith("Smoothed text") for item in framed.presentation.smoothed)
    assert len(model.prompts) == 2 and "3 to 5 plain sentences" in model.prompts[1] and "Smoothed text 1." in model.prompts[1]
    assert framed.presentation.direct_answer.summary == "A plain answer." and framed.warnings == []


def test_a_failing_presentation_text_is_a_warning_not_an_error(report, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_steps, "complete_text", _PresentationStub(fail=True))
    framed = _report_with_presentation(report)
    pipeline = _pipeline(report, tmp_path, [], [], use_frame=True)
    asyncio.run(pipeline._add_presentation_texts(framed, _logger(tmp_path, report), _no_status))
    assert framed.presentation.direct_answer is None and framed.presentation.smoothed == []
    assert any("Presentation texts" in warning for warning in framed.warnings)
    assert framed.related_work_markdown  # the review itself is untouched


def test_the_request_can_switch_the_frame_on_without_changing_the_default():
    from app.config import apply_runtime_overrides
    from app.models import RuntimeSettings

    assert Settings(llm_api_key="k").use_frame is False
    overridden = apply_runtime_overrides(Settings(llm_api_key="k"), RuntimeSettings(use_frame=True).model_dump())
    assert overridden.use_frame is True
    unchanged = apply_runtime_overrides(Settings(llm_api_key="k"), RuntimeSettings().model_dump())
    assert unchanged.use_frame is False


def _matrix_frame(report):
    first = report.outline.sections[0].paper_ids[:2]
    return _matrix(report, first)


def test_other_arms_keep_five_agents_and_no_frame(report, tmp_path):
    outline_calls: list = []
    result, agents = _run(_pipeline(report, tmp_path, [], outline_calls), report)
    assert agents == ["SearchAgent", "UnitAgent", "OutlineAgent", "EdgeAgent", "WriterAgent"]
    assert outline_calls == [{}] and result.query_frame is None and result.aspect_matrix == [] and result.presentation is None
    assert result.writer_diagnostics["group_writer_prompt_version"] == "v9"


def test_a_failing_frame_step_stops_the_run(report, tmp_path):
    def broken(question, units, papers, settings):
        raise ValueError("no valid answer")

    pipeline = _pipeline(report, tmp_path, [], [], use_frame=True, frame_builder=broken)
    with pytest.raises(ValueError):
        _run(pipeline, report)


def test_vera_q_is_an_arm_and_builds_a_frame_pipeline():
    assert "vera-q" in runner.ARMS and "vera" in runner.ARMS
    source = Path(runner.__file__).read_text(encoding="utf-8")
    assert 'use_frame=arm == "vera-q"' in source
