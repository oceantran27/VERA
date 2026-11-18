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
        build_q_merge_prompt(report.question, ["a", "b"]),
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

    answer = build_direct_answer_prompt(report.question, report.outline.sections, report.writer_trace, ["a smoothed statement"])
    assert not re.search(r"<[A-Z]{2,}>", answer) and "a smoothed statement" in answer
    assert report.writer_trace[0].text in answer and report.outline.sections[0].definition in answer


def test_smoothing_items_carry_their_relation_and_the_papers_block_has_two_variants(report):
    from app.services.query_frame import build_presentation
    from app.services.query_frame_prompts import build_smooth_prompt, papers_block, smoothing_items, smoothing_relations

    presentation = build_presentation(report)
    items, relations = smoothing_items(presentation), smoothing_relations(presentation)
    assert len(items) == len(relations) and set(relations) <= {"alternative", "support", "conflict"}
    title_only = build_smooth_prompt(presentation, papers_block(report, presentation, False), False)
    with_abstract = build_smooth_prompt(presentation, papers_block(report, presentation, True), True)
    for prompt in (title_only, with_abstract):
        assert "<ABSTRACT_NOTE>" not in prompt and "<PAPERS>" not in prompt and "<ITEMS>" not in prompt
        assert f"\n1. Relation: {relations[0]}. " in prompt
    assert "Abstract:" not in title_only.split("### INPUT")[1] and "Abstract:" in with_abstract.split("### INPUT")[1]
    assert "\n  Abstract: " in with_abstract.split("### 7. EXAMPLES")[1].split("### 8.")[0] and "Abstract:" not in title_only.split("### 7. EXAMPLES")[1].split("### 8.")[0]
    labels = {ev.label for _, evidence in items for ev in evidence}
    assert all(f"[{label}] " in title_only.split("### INPUT")[1] for label in labels)


def test_the_common_point_lead_is_related_findings(report):
    from app.services.query_frame import build_presentation

    leads = [item.lead for item in build_presentation(report).common]
    assert all(lead.startswith("Related findings of [R") for lead in leads)
