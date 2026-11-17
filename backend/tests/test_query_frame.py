"""Tests of the query frame checks and the presentation layer (DEC-ARCH-37). Input: the saved reports of the real v9 run on
the 50 OARelatedWork targets (`data/oarw/test_50/vera-v9-r2.db`, skipped when absent). No model answer for `Q` or `A` exists
before the prompts are written, so those checks use real queries and real units with one value changed."""
import json
import sqlite3
from pathlib import Path

import pytest

from app.models import AspectDraft, AspectMatrixDraft, MatrixRowDraft, QueryFrameDraft, ResearchReport
from app.services.query_frame import (
    K_MAX_ASPECTS,
    aspects_of_section,
    build_frame,
    build_matrix,
    build_presentation,
    frame_faults,
    matrix_faults,
    over_cap,
    presentation_faults,
)

DB = Path(__file__).resolve().parents[1] / "data" / "oarw" / "test_50" / "vera-v9-r2.db"

pytestmark = pytest.mark.skipif(not DB.exists(), reason="saved v9 reports of the 50 targets are absent")


@pytest.fixture(scope="module")
def reports() -> list[ResearchReport]:
    connection = sqlite3.connect(DB)
    try:
        return [ResearchReport.model_validate(json.loads(p)) for (p,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()


def test_old_reports_load_without_the_new_fields(reports):
    assert len(reports) >= 1
    assert all(r.query_frame is None and r.aspect_matrix == [] and r.presentation is None for r in reports)


def test_presentation_of_every_report_is_the_original_text(reports):
    for report in reports:
        presentation = build_presentation(report)
        assert presentation_faults(report, presentation) == [], report.question[:80]
        for part in (presentation.common, presentation.tradeoffs):
            assert all(item.evidence for item in part)
        assert all(item.branches and not item.evidence for item in presentation.approaches)
        sections = [item.section for item in presentation.approaches]
        assert len(sections) == len(set(sections))  # a section appears once, however many connected groups it has


def test_parts_follow_the_edges(reports):
    for report in reports:
        presentation = build_presentation(report)
        relations = [e.relation for e in report.edges]
        assert bool(presentation.common) == ("support" in relations)
        assert bool(presentation.tradeoffs) == ("conflict" in relations)
        assert bool(presentation.approaches) == ("alternative" in relations)
        assert len(presentation.section_questions) == len(report.outline.sections)
        assert presentation.understood == [] and presentation.coverage == []


def test_a_changed_sentence_or_label_is_a_fault(reports):
    report = next(r for r in reports if build_presentation(r).approaches)
    presentation = build_presentation(report)
    evidence = presentation.approaches[0].branches[0][0]
    original = evidence.text
    evidence.text = original + " extra"
    assert presentation_faults(report, presentation)
    evidence.text = original
    evidence.label = "R99"
    assert presentation_faults(report, presentation)


def _frame_query(report):
    query = report.question
    start = query.index('"') + 1
    return query, query[start : start + 25]


def test_frame_checks_on_the_real_query(reports):
    query, span = _frame_query(reports[0])
    draft = QueryFrameDraft(aspects=[AspectDraft(label="topic", display=span, span=span), AspectDraft(label="method", display="how it is done")])
    assert frame_faults(draft, query) == []
    frame = build_frame(draft, query, "test", "m")
    assert [a.inferred for a in frame.aspects] == [False, True] and frame.warnings == []

    bad = QueryFrameDraft(aspects=[AspectDraft(label="topic", span=span + " not in the query")])
    assert frame_faults(bad, query)
    same = QueryFrameDraft(aspects=[AspectDraft(label="topic"), AspectDraft(label=" Topic ")])
    assert frame_faults(same, query)
    assert frame_faults(QueryFrameDraft(aspects=[]), query)


def test_cap_is_counted_and_never_cut(reports):
    query, _ = _frame_query(reports[0])
    draft = QueryFrameDraft(aspects=[AspectDraft(label=f"aspect {i}") for i in range(K_MAX_ASPECTS + 2)])
    assert over_cap(draft)
    frame = build_frame(draft, query)
    assert len(frame.aspects) == K_MAX_ASPECTS + 2 and frame.warnings


def test_matrix_checks_and_sections(reports):
    report = reports[0]
    query, span = _frame_query(report)
    frame = build_frame(QueryFrameDraft(aspects=[AspectDraft(label="topic", span=span), AspectDraft(label="method")]), query)
    first_paper = report.outline.sections[0].paper_ids[0]
    number = next(i for i, u in enumerate(report.units, 1) if u.paper_id == first_paper)
    draft = AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic", units=[number]), MatrixRowDraft(aspect="method", units=[])])
    assert matrix_faults(draft, frame, len(report.units)) == []
    rows = build_matrix(draft, frame, report.units)
    assert [r.found for r in rows] == [True, False]
    assert rows[0].units[0].paper_id == first_paper
    assert aspects_of_section(rows, report.outline.sections[0]) == ["topic"]

    for broken in (
        AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic", units=[len(report.units) + 1]), MatrixRowDraft(aspect="method")]),
        AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic", units=[number, number]), MatrixRowDraft(aspect="method")]),
        AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic")]),
        AspectMatrixDraft(matrix=[MatrixRowDraft(aspect="topic"), MatrixRowDraft(aspect="method"), MatrixRowDraft(aspect="other")]),
    ):
        assert matrix_faults(broken, frame, len(report.units))
