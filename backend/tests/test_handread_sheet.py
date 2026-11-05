from __future__ import annotations

from pathlib import Path

import pytest

from app.store import SQLiteReportStore
from scripts.handread_sheet import cited_sentences, multi_cited_sentences, traced_sources

VERA_DB = Path("data/oarw/sample/vera-core.db")
FLAT_DB = Path("data/oarw/sample/writer-flat.db")


def _report(db: Path):
    if not db.exists():
        pytest.skip("saved OARelatedWork run not available")
    store = SQLiteReportStore(str(db))
    return store.get(store.list_reports(5)[0].id)


def test_multi_cited_sentences_on_a_real_saved_draft() -> None:
    report = _report(VERA_DB)

    found = multi_cited_sentences(report.related_work_markdown)

    assert all(len(labels) >= 2 for _, labels in found)
    assert all(label in {r.label for r in report.references} for _, labels in found for label in labels)


def test_cited_sentences_include_single_cited_ones() -> None:
    report = _report(VERA_DB)

    every = cited_sentences(report.related_work_markdown)
    multi = cited_sentences(report.related_work_markdown, 2)

    assert len(every) > len(multi) > 0
    assert any(len(labels) == 1 for _, labels in every)
    assert all(label in {r.label for r in report.references} for _, labels in every for label in labels)


def test_traced_sources_are_exact_abstract_sentences_and_empty_for_the_flat_writer() -> None:
    report = _report(VERA_DB)
    single = [(s, l) for s, l in cited_sentences(report.related_work_markdown) if len(l) == 1]
    abstracts = {r.label: next(p for p in report.papers if p.id == r.paper_id).abstract for r in report.references}

    traced = [traced_sources(report, s, l) for s, l in single]
    found = [(label, text) for t in traced for label, texts in t.items() for text in texts]

    assert found, "a traced single-cited sentence must yield original abstract sentences"
    assert all(text in abstracts[label] for label, text in found)

    flat = _report(FLAT_DB)
    assert all(not traced_sources(flat, s, l) for s, l in cited_sentences(flat.related_work_markdown))
