"""The draft prompts of the query frame fill every placeholder from the real units of a saved v9 report (no model call)."""
import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.models import ResearchReport
from app.services.query_frame_prompts import build_a_prompt, build_q_merge_prompt, build_q_prompt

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


def test_prompts_have_no_open_placeholder(report):
    labels = {ref.paper_id: ref.label for ref in report.references}
    prompts = [
        build_q_prompt(report.question),
        build_q_merge_prompt(report.question, [{"label": "a", "display": "a", "span": None}]),
        build_a_prompt(["topic", "method"], report.units, labels),
    ]
    for prompt in prompts:
        assert not re.search(r"<[A-Z]{2,}>", prompt)
    assert report.question in prompts[0]


def test_a_prompt_numbers_follow_the_units(report):
    labels = {ref.paper_id: ref.label for ref in report.references}
    prompt = build_a_prompt(["topic"], report.units, labels)
    last = report.units[-1]
    assert f"{len(report.units)}. [{labels[last.paper_id]}] {last.text}" in prompt


def test_smoothing_and_direct_answer_prompts(report):
    from app.services.query_frame import build_presentation
    from app.services.query_frame_prompts import build_direct_answer_prompt, build_smooth_prompt, smoothing_items

    presentation = build_presentation(report)
    items = smoothing_items(presentation)
    prompt = build_smooth_prompt(presentation)
    assert not re.search(r"<[A-Z]{2,}>", prompt)
    assert items and all(evidence for _, evidence in items)
    assert f"\n{len(items)}. " in "\n" + prompt
    first = items[0][1][0]
    assert f"[{first.label}] {first.text}" in prompt

    answer = build_direct_answer_prompt(report.question, ["topic"], report.outline.sections, report.writer_trace)
    assert not re.search(r"<[A-Z]{2,}>", answer)
    assert report.writer_trace[0].text in answer and report.outline.sections[0].definition in answer
