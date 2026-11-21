"""Smoothing and direct answer (DEC-ARCH-37). Input: the saved reports of the real `vera` run on the first five
OARelatedWork targets (`data/oarw/test_50/vera-q-pilot5.db`, skipped when absent). The model is replaced by a stub whose
answers are computed from those reports (no paid call). The steps check structure only; wording is read by hand."""
import json
import sqlite3
from pathlib import Path

import pytest

from app.config import Settings
from app.models import ResearchReport
from app.services import frame_steps
from app.services.frame_steps import FRAME_ATTEMPTS, direct_answer, smooth_presentation
from app.services.query_frame_prompts import smoothing_items

DB = Path(__file__).resolve().parents[1] / "data" / "oarw" / "test_50" / "vera-q-pilot5.db"

pytestmark = pytest.mark.skipif(not DB.exists(), reason="saved reports of the arm vera are absent")


@pytest.fixture(scope="module")
def reports() -> list[ResearchReport]:
    connection = sqlite3.connect(DB)
    try:
        return [ResearchReport.model_validate(json.loads(p)) for (p,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()


class Stub:
    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, settings, prompt):
        self.prompts.append(prompt)
        return self.answers[min(len(self.prompts), len(self.answers)) - 1]


@pytest.fixture
def stub(monkeypatch):
    def install(*answers):
        calls = Stub(answers)
        monkeypatch.setattr(frame_steps, "complete_text", calls)
        return calls

    return install


def _smooth_answer(report) -> str:
    rows = [{"item": n, "text": " ".join(f"[{ev.label}] {ev.text}" for ev in evidence)} for n, (_, evidence) in enumerate(smoothing_items(report.presentation), 1)]
    return json.dumps({"items": rows})


def test_smoothing_keeps_the_original_sentences_beside_the_text(reports, stub, tmp_path):
    cache = str(tmp_path / "frames.json")
    for report in reports:
        items = smoothing_items(report.presentation)
        assert items
        calls = stub(_smooth_answer(report))
        smoothed = smooth_presentation(report, Settings(llm_api_key="k"), cache)
        assert len(smoothed) == len(items) and len(calls.prompts) == 1
        for row, (lead, evidence) in zip(smoothed, items):
            assert row.lead == lead and row.evidence == evidence and row.text
        smooth_presentation(report, Settings(llm_api_key="k"), cache)
        assert len(calls.prompts) == 1  # second call hits the cache


def test_smoothing_asks_again_when_an_item_is_missing(reports, stub):
    report = reports[0]
    rows = json.loads(_smooth_answer(report))["items"]
    calls = stub(json.dumps({"items": rows[:-1]}), json.dumps({"items": rows}))
    assert len(smooth_presentation(report, Settings(llm_api_key="k"))) == len(rows) and len(calls.prompts) == 2
    assert "### CORRECTION" in calls.prompts[1] and "missing" in calls.prompts[1]


def test_smoothing_raises_after_two_unusable_answers(reports, stub):
    calls = stub("not json")
    with pytest.raises(ValueError):
        smooth_presentation(reports[0], Settings(llm_api_key="k"))
    assert len(calls.prompts) == FRAME_ATTEMPTS


def test_smoothing_needs_no_call_without_items(reports, stub):
    report = reports[0].model_copy(deep=True)
    report.presentation.approaches, report.presentation.common, report.presentation.tradeoffs = [], [], []
    calls = stub("unused")
    assert smooth_presentation(report, Settings(llm_api_key="k")) == [] and calls.prompts == []


def test_direct_answer_prompt_holds_the_real_sections_and_sentences(reports, stub):
    for report in reports:
        calls = stub(json.dumps({"summary": report.writer_trace[0].text}))
        answer = direct_answer(report, Settings(llm_api_key="k"))
        prompt = calls.prompts[0]
        assert answer.summary == report.writer_trace[0].text and answer.prompt_version == "d5-draft"
        for section in report.outline.sections:
            assert section.name in prompt
        assert all(sentence.text in prompt for sentence in report.writer_trace)
        assert "Aspects:" not in prompt  # the aspects of the query frame are not given (an aspect word may still occur in the sentences)


def test_an_empty_summary_is_asked_again_then_raises(reports, stub):
    calls = stub(json.dumps({"summary": "  "}))
    with pytest.raises(ValueError):
        direct_answer(reports[0], Settings(llm_api_key="k"))
    assert len(calls.prompts) == FRAME_ATTEMPTS
