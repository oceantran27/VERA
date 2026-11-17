"""Tests of scripts/query_relevance.py on the saved reports of the OARelatedWork test split (skipped when absent)."""
from pathlib import Path

import numpy as np
import pytest

from scripts import query_relevance as qr

DATA = Path(__file__).resolve().parents[1] / "data" / "oarw" / "test"
ARM_DB = DATA / "vera-v7-r1.db"

pytestmark = pytest.mark.skipif(not ARM_DB.exists(), reason="saved reports of the test split are absent")


@pytest.fixture(scope="module")
def report() -> dict:
    reports, _ = qr.load_reports(str(ARM_DB))
    return next(report for report in reports.values() if report.get("writer_trace"))


def test_one_report_per_question():
    reports, extra = qr.load_reports(str(ARM_DB))
    assert extra >= 0 and len(reports) >= 1
    assert all(report["question"] == question for question, report in reports.items())


def test_title_query_is_the_quoted_title(report):
    title = qr.query_text(report["question"], "title")
    assert title and title in report["question"] and len(title) < len(report["question"])
    assert qr.query_text(report["question"], "question") == report["question"]


def test_used_units_belong_to_cited_papers(report):
    used = qr.used_units_by_paper(report)
    assert used
    known = {(unit["paper_id"], unit["unit_id"]) for unit in report["units"]}
    labels = {ref["paper_id"]: ref["label"] for ref in report["references"]}
    cited = qr.cited_labels(report["related_work_markdown"])
    for paper_id, unit_ids in used.items():
        assert labels[paper_id] in cited
        assert any((paper_id, unit_id) in known for unit_id in unit_ids)


def test_measure_with_the_local_model(report):
    from app.config import get_settings
    from app.embeddings import load_local_embedding_model

    model = load_local_embedding_model(get_settings().local_embedding_model)
    encode = lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=float)  # noqa: E731
    row = qr.measure(report, "question", encode)
    assert row["sentences"] > 0 and row["papers"] == len(report["papers"])
    for key in ("written", "pool", "cited_paper"):
        assert -1.0 <= row[key] <= 1.0
    assert row["lift"] == pytest.approx(row["written"] - row["pool"])
    assert 0.0 <= row["top1_used"] <= 1.0 and 0.0 < row["top1_chance"] <= 1.0
