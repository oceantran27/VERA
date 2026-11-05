from __future__ import annotations

from pathlib import Path

import pytest

from app.store import SQLiteReportStore
from scripts.handread_sheet import multi_cited_sentences


def test_multi_cited_sentences_on_a_real_saved_draft() -> None:
    db = Path("data/oarw/sample/vera-core.db")
    if not db.exists():
        pytest.skip("saved OARelatedWork run not available")
    store = SQLiteReportStore(str(db))
    report = store.get(store.list_reports(5)[0].id)

    found = multi_cited_sentences(report.related_work_markdown)

    assert all(len(labels) >= 2 for _, labels in found)
    assert all(label in {r.label for r in report.references} for _, labels in found for label in labels)
