"""Tests for scripts/backfill_report_edges.py on a copy of the saved real 50-target reports (skipped when absent)."""
import shutil
from pathlib import Path

import pytest

from app.store import SQLiteReportStore
from scripts.backfill_report_edges import backfill

SOURCE = Path("data/oarw/test_50/vera-v9-r2.db")

pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="saved vera-v9-r2 reports absent")


def _copy(tmp_path) -> str:
    target = tmp_path / "copy.db"
    shutil.copy(SOURCE, target)
    return str(target)


def test_dry_run_changes_nothing_and_write_fills_only_the_edges(tmp_path):
    db = _copy(tmp_path)
    store = SQLiteReportStore(db)
    for summary in store.list_reports(limit=1000):  # the saved reports may already be filled: start from reports without edges
        store.save(store.get(summary.id).model_copy(update={"edges": []}))
    before = {s.id: store.get(s.id) for s in store.list_reports(limit=1000)}
    assert all(report.edges == [] for report in before.values())

    stats = backfill(db)
    assert stats["filled"] == len(before) and stats["failed"] == []
    assert all(store.get(i).edges == [] for i in before)  # nothing was saved

    stats = backfill(db, write=True)
    expected = sum(
        len(pair_list)
        for report in before.values()
        for pair_list in [p for record in report.writer_diagnostics["edge_plan"] if record.get("section") for p in [record.get("pairs", [])]]
    )
    assert stats["edges"] == expected > 0
    for report_id, old in before.items():
        new = store.get(report_id)
        assert new.model_dump(exclude={"edges"}) == old.model_dump(exclude={"edges"})  # text, trace, units, dates unchanged
        units = {(u.paper_id, u.unit_id) for u in new.units}
        assert all(
            e.a_unit_ids and e.b_unit_ids
            and all((e.a_paper_id, u) in units for u in e.a_unit_ids) and all((e.b_paper_id, u) in units for u in e.b_unit_ids)
            for e in new.edges
        )

    again = backfill(db, write=True)  # a second run leaves the filled reports alone
    assert again["filled"] == 0 and again["has_edges"] == len(before) - again["no_edge_log"]
