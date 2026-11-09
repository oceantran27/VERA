from __future__ import annotations

import asyncio
import contextlib
import json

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


def test_lean_edge_arm_settings() -> None:
    settings = Settings(llm_api_key="test-key")
    arm = runner.settings_for_arm(settings, "vera")
    assert (arm.outline_mode, arm.writer_mode, arm.group_plan_source) == ("cluster", "groups", "edges")
    arm_edge = runner.settings_for_arm(settings, "lean-edge")
    assert (arm_edge.outline_mode, arm_edge.writer_mode, arm_edge.group_plan_source) == ("cluster", "groups", "edges")
    assert "vera" in runner.ARMS and "lean-edge" in runner.ARMS
    assert set(runner.LEAN_ARMS) == {"lean-sent", "lean-edge"}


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


def test_lean_edge_arm_is_lean_sent_with_the_group_writer_on_edge_groups() -> None:
    settings = Settings(llm_api_key="test-key")
    arm = runner.settings_for_arm(settings, "lean-edge")

    assert (arm.outline_mode, arm.writer_mode, arm.group_plan_source) == ("cluster", "groups", "edges")
    assert "lean-edge" in runner.ARMS and set(runner.LEAN_ARMS) == {"lean-sent", "lean-edge"}


def test_lean_arm_uses_the_cluster_outline_and_needs_the_given_papers() -> None:
    settings = Settings(llm_api_key="test-key")
    arm = runner.settings_for_arm(settings, "lean-sent")

    assert arm.outline_mode == "cluster"
    assert "lean-sent" in runner.ARMS
