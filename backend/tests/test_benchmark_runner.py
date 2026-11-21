from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import pytest

import run_benchmark_pipeline as runner
from app.config import Settings
from app.models import Paper, SearchResults


def _questions(tmp_path) -> str:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps([{"id": f"Q{i:02d}", "domain": "cs", "topic": f"t{i}", "question": f"question {i}?"} for i in range(1, 5)]),
        encoding="utf-8",
    )
    return str(path)


def test_arm_names() -> None:
    assert "vera" in runner.ARMS and "lean-edge" in runner.ARMS
    assert set(runner.LEAN_ARMS) == {"lean-sent", "lean-edge"}


def test_pipeline_arm_flags() -> None:
    """(use_edges, use_outline, use_frame): `vera` is the main six-agent configuration, `*-noframe*` are the five-agent ones."""
    assert runner.PIPELINE_ARMS == {
        "vera": (True, True, True),
        "vera-noframe": (True, True, False),
        "vera-noedges": (False, True, True),
        "vera-nograph": (False, False, True),
        "vera-noframe-noedges": (False, True, False),
        "vera-noframe-nograph": (False, False, False),
    }
    assert set(runner.PIPELINE_ARMS) <= set(runner.ARMS)


def test_load_questions_applies_start_id_then_limit(tmp_path) -> None:
    questions = runner.load_questions(_questions(tmp_path), start_id="Q02", limit=2)

    assert [q["id"] for q in questions] == ["Q02", "Q03"]


def test_search_check_counts_papers_with_abstract_and_flags_short_questions(tmp_path, monkeypatch) -> None:
    def papers(count: int, with_abstract: int) -> SearchResults:
        return SearchResults(
            papers=[
                Paper(id=f"p{i}", title="t", abstract="a" if i < with_abstract else "", source="arxiv", url="u", year=2020, authors=[])
                for i in range(count)
            ],
            warnings=[],
        )

    answers = {"question 1?": papers(20, 20), "question 2?": papers(12, 11), "question 3?": papers(8, 8)}

    class FakeAgent:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def run(self, question: str, limit: int) -> SearchResults:
            if question == "question 4?":
                raise RuntimeError("api down")
            assert limit == 20
            return answers[question]

    monkeypatch.setattr(runner, "SearchAgent", FakeAgent)
    monkeypatch.setattr(runner, "EmbeddingService", lambda settings: None)
    monkeypatch.setattr(runner, "dspy_context", lambda settings: contextlib.nullcontext())
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(llm_api_key="test-key"))
    output = tmp_path / "check.json"

    rows = asyncio.run(runner.run_search_check(_questions(tmp_path), output_path=str(output), delay=0))

    assert [(r["id"], r["with_abstract"], r["enough"], r["full"]) for r in rows] == [
        ("Q01", 20, True, True),
        ("Q02", 11, True, False),
        ("Q03", 8, False, False),
        ("Q04", 0, False, False),
    ]
    assert "error" in rows[3]
    assert json.loads(output.read_text(encoding="utf-8")) == rows


def test_search_check_saves_after_each_question_and_rerun_only_retries_failed_ones(tmp_path, monkeypatch, capsys) -> None:
    calls: list[str] = []
    down = {"question 2?"}

    class FakeAgent:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def run(self, question: str, limit: int) -> SearchResults:
            calls.append(question)
            if question in down:
                raise RuntimeError("rate limited")
            papers = [Paper(id=f"p{i}", title="t", abstract="a", source="arxiv", url="u", year=2020, authors=[]) for i in range(12)]
            return SearchResults(papers=papers, warnings=[])

    monkeypatch.setattr(runner, "SearchAgent", FakeAgent)
    monkeypatch.setattr(runner, "EmbeddingService", lambda settings: None)
    monkeypatch.setattr(runner, "dspy_context", lambda settings: contextlib.nullcontext())
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(llm_api_key="test-key"))
    output = tmp_path / "check.json"
    questions = _questions(tmp_path)

    asyncio.run(runner.run_search_check(questions, output_path=str(output), delay=0))
    first = capsys.readouterr().out

    assert "Failed, rerun to retry only these: Q02" in first
    assert "Below 10 papers" not in first  # a failed question is not a short one
    assert [r["id"] for r in json.loads(output.read_text(encoding="utf-8")) if "error" in r] == ["Q02"]

    calls.clear()
    down.clear()
    rows = asyncio.run(runner.run_search_check(questions, output_path=str(output), delay=0))

    assert calls == ["question 2?"]
    assert [(r["id"], r["enough"]) for r in rows] == [("Q01", True), ("Q02", True), ("Q03", True), ("Q04", True)]
    assert not any("error" in r for r in rows)


def test_load_saved_extraction_reads_units_of_a_real_run() -> None:
    import pytest
    from pathlib import Path

    from app.store import SQLiteReportStore

    db = Path("data/bench_vera-core_q04_new_prompts.db")
    if not db.exists():
        pytest.skip("real Q04 run not available")
    store = SQLiteReportStore(str(db))
    summary = store.list_reports(limit=10)[0]

    saved = runner.load_saved_extraction(store, summary.question.upper())  # question match ignores case

    assert saved is not None
    units, _ = saved
    assert units
    assert runner.load_saved_extraction(store, "a question that was never run") is None


def test_lean_edge_arm_is_a_lean_arm() -> None:
    assert "lean-edge" in runner.ARMS and set(runner.LEAN_ARMS) == {"lean-sent", "lean-edge"}


def test_lean_sent_arm_needs_the_given_papers() -> None:
    assert "lean-sent" in runner.ARMS


# --- arm vera-direct: one prompt with the question and the papers, no VERA step ---------------------------------------
_OARW_PAPERS = Path("data/oarw/test_50/papers.json")
needs_papers = pytest.mark.skipif(not _OARW_PAPERS.exists(), reason="data/oarw/test_50/papers.json absent")


def _real_target() -> tuple[str, list[Paper]]:
    raw = json.loads(_OARW_PAPERS.read_text(encoding="utf-8"))
    question = next(iter(raw))
    return question, [Paper(**paper) for paper in raw[question]][: runner.PAPER_LIMIT]


def test_the_direct_arms_are_registered_and_need_the_given_papers() -> None:
    assert set(runner.DIRECT_ARMS) == {"vera-direct", "vera-direct-d2"} and set(runner.DIRECT_ARMS) <= set(runner.ARMS)
    assert runner.DIRECT_PROMPT_OF_ARM == {"vera-direct": "d1", "vera-direct-d2": "d2"}


def test_the_d2_prompt_is_d1_plus_the_rule_to_cite_every_paper() -> None:
    rule = "4. Cite every paper listed under INPUT at least once.\n"
    d1, d2 = runner.DIRECT_PROMPTS["d1"], runner.DIRECT_PROMPTS["d2"]
    assert rule in d2 and rule not in d1 and d2.replace(rule, "") == d1


@needs_papers
def test_the_d2_prompt_and_report_carry_their_version() -> None:
    question, papers = _real_target()
    assert "Cite every paper" in runner.build_direct_prompt(question, papers, "d2")
    assert "Cite every paper" not in runner.build_direct_prompt(question, papers)
    report = runner.build_direct_report(question, papers, "Text [R1].", "d2")
    assert report.writer_diagnostics["direct_prompt_version"] == "d2"


@needs_papers
def test_the_direct_prompt_holds_the_question_and_every_title_and_abstract() -> None:
    question, papers = _real_target()
    prompt = runner.build_direct_prompt(question, papers)
    assert question in prompt and "<<" not in prompt
    for index, paper in enumerate(papers, start=1):
        assert f"[R{index}] {paper.title}" in prompt and paper.abstract.strip() in prompt


@needs_papers
def test_the_direct_report_builds_the_reference_list_by_code() -> None:
    question, papers = _real_target()
    # a model answer of the shape the prompt asks for: prose with labels, one label that does not exist and a reference list
    # of its own that code must drop (the answer text is a stand-in for the model; the papers are real)
    text = f"Papers study the topic [R1], [R2, R3] and [R{len(papers) + 5}].\n\n## References\n\n- [R1] invented"
    report = runner.build_direct_report(question, papers, text)
    body, references = report.related_work_markdown.split("## References", 1)
    assert "invented" not in references and f"[R{len(papers) + 5}]" not in references
    assert [line.split("]")[0] for line in references.strip().splitlines()] == ["- [R1", "- [R2", "- [R3"]
    assert [r.label for r in report.references] == [f"R{i}" for i in range(1, len(papers) + 1)]
    assert report.units == [] and report.outline is None and report.edges == [] and report.writer_trace == []
    assert report.writer_diagnostics["planner"] == "direct"


@needs_papers
def test_the_direct_question_makes_one_call_and_saves_the_report(monkeypatch) -> None:
    question, papers = _real_target()
    calls: list[str] = []

    def answer(settings, prompt):
        calls.append(prompt)
        return "Text [R1]."

    monkeypatch.setattr(runner, "complete_text", answer)

    class Store:
        def save(self, report):
            self.report = report

    store = Store()
    report = asyncio.run(runner.process_direct_question(Settings(), store, {"id": "Q01", "question": question}, papers, 1, 1))
    assert len(calls) == 1 and calls[0] == runner.build_direct_prompt(question, papers)
    assert store.report is report and report.question == question


# --- arm vera-copy: the first original abstract sentence of every given paper, no LLM (DEC-EVAL-31) -----------------------
def test_the_copy_arm_is_registered_and_needs_the_given_papers() -> None:
    assert set(runner.COPY_ARMS) == {"vera-copy"} and set(runner.COPY_ARMS) <= set(runner.ARMS)


@needs_papers
def test_the_copy_report_cites_each_paper_with_its_own_first_sentence() -> None:
    from app.evaluation.ast_parser import parse_markdown_document  # noqa: F401  (the harness reads the same markdown)
    from app.utils.sentence_tokenizer import extract_citation_labels

    question, papers = _real_target()
    report = runner.build_copy_report(question, papers)
    body, references = report.related_work_markdown.split("## References", 1)
    first = {}
    for unit in report.units:
        first.setdefault(unit.paper_id, unit)
    assert len(report.writer_trace) == len(papers) - len(report.writer_diagnostics["papers_without_units"])
    for number, (paper, sentence) in enumerate(zip(papers, report.writer_trace), start=1):
        assert sentence.unit_ids == [first[paper.id].unit_id]
        assert extract_citation_labels(sentence.text) == [f"R{number}"]
        assert first[paper.id].text.rstrip(".?!") in sentence.text  # the original sentence, not rewritten
    assert [r.label for r in report.references] == [f"R{i}" for i in range(1, len(papers) + 1)]
    assert len(references.strip().splitlines()) == len(report.writer_trace)
    assert report.outline is None and report.edges == [] and report.writer_diagnostics["planner"] == "copy-first"


@needs_papers
def test_the_copy_question_saves_the_report_without_any_llm_call(monkeypatch) -> None:
    question, papers = _real_target()
    monkeypatch.setattr(runner, "complete_text", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no LLM call")))

    class Store:
        def save(self, report):
            self.report = report

    store = Store()
    report = runner.process_copy_question(store, {"id": "Q01", "question": question}, papers, 1, 1)
    assert store.report is report and report.question == question
