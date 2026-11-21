"""Golden tests on the real saved reports of the 50 test targets (`data/oarw/test_50/`, outside Git).

They guard the refactors of the codebase: the deterministic parts (scoring, the presentation layer, loading of old reports)
must give exactly what they gave when the saved results were written. Every input is a real saved report, never a stub.
A test skips when its data file is absent.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from app.evaluation.eval_runner import run_benchmark
from app.models import ResearchReport
from app.services.query_frame import build_presentation

DATA = Path(__file__).resolve().parent.parent / "data" / "oarw" / "test_50"
QUESTIONS = DATA / "questions.json"

# (arm database, name of the saved results file, arm name given when the results were scored; "vera" here is the five-agent
# configuration now called vera-noframe: the name is stored in the saved scorecard, so it is not changed)
SCORED = [("vera-v9-r2", "vera-v9-r2", "vera-v9-r2"), ("vera-5le-r1", "vera-5le-r1", "vera")]


def _reports(db: Path) -> list[ResearchReport]:
    connection = sqlite3.connect(db)
    try:
        return [ResearchReport.model_validate_json(payload) for (payload,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()


def _without_time(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if key != "benchmark_timestamp"}


@pytest.mark.parametrize("db_name, results_name, arm", SCORED)
def test_scoring_a_saved_arm_reproduces_its_saved_results(db_name, results_name, arm, tmp_path):
    db, saved = DATA / f"{db_name}.db", DATA / f"results_{results_name}.json"
    if not (db.exists() and saved.exists() and QUESTIONS.exists()):
        pytest.skip("saved arm or results not present")
    output = tmp_path / f"results_{arm}.json"
    asyncio.run(run_benchmark(db_path=str(db), output_file=str(output), questions_file=str(QUESTIONS), log_dir=str(tmp_path / "logs"), arm=arm))
    now = _without_time(json.loads(output.read_text(encoding="utf-8")))
    before = _without_time(json.loads(saved.read_text(encoding="utf-8")))
    assert now["overall_metrics"] == before["overall_metrics"]
    assert now["domain_breakdown"] == before["domain_breakdown"]
    assert now["detailed_reports"] == before["detailed_reports"]
    assert now["scorecard"] == before["scorecard"]


def test_the_presentation_layer_of_a_saved_vera_q_report_is_rebuilt_exactly():
    db = DATA / "vera-q-5le-pilot5.db"
    if not db.exists():
        pytest.skip("saved vera-q reports not present")
    reports = _reports(db)
    assert reports
    for report in reports:
        assert report.presentation is not None
        assert build_presentation(report).model_dump() == report.presentation.model_dump()


def test_every_saved_database_still_loads_through_the_report_model():
    databases = sorted(DATA.glob("*.db")) if DATA.exists() else []
    if not databases:
        pytest.skip("no saved databases present")
    for db in databases:
        connection = sqlite3.connect(db)
        try:
            has_reports = connection.execute("SELECT name FROM sqlite_master WHERE name = 'reports'").fetchone()
        finally:
            connection.close()
        if has_reports:
            assert _reports(db), db.name
