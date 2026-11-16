"""Fill `ResearchReport.edges` of saved reports from the edge log kept in `writer_diagnostics["edge_plan"]` (no LLM call).

Reports saved before the field existed have `edges == []`, but their diagnostics hold the validated edges as unit numbers of
that run's cards. The cards are rebuilt from the report's own papers, units and outline (`build_unit_cards`, deterministic),
so the numbers map back to unit ids exactly as in the run. Only `edges` changes. Without `--write` nothing is saved.

    PYTHONPATH=. python scripts/backfill_report_edges.py --db-path data/oarw/test_50/vera-v9-r2.db [--write] [--force]
"""
from __future__ import annotations

import argparse

from app.services.edge_plan import report_edges
from app.services.group_plan import build_unit_cards
from app.store import SQLiteReportStore


def backfill(db_path: str, write: bool = False, force: bool = False) -> dict:
    store = SQLiteReportStore(db_path)
    stats: dict = {"reports": 0, "filled": 0, "edges": 0, "has_edges": 0, "no_edge_log": 0, "failed": []}
    for summary in store.list_reports(limit=100_000):
        report = store.get(summary.id)
        stats["reports"] += 1
        if report.edges and not force:
            stats["has_edges"] += 1
            continue
        log = report.writer_diagnostics.get("edge_plan")
        if not log:  # a report of an arm without edges, or saved before the log existed
            stats["no_edge_log"] += 1
            continue
        _, int_map, _ = build_unit_cards(report.papers, report.units, report.outline)
        try:
            edges = report_edges(log, int_map)
        except KeyError as exc:  # a unit number the rebuilt cards do not have: the report is left as it is
            stats["failed"].append((report.id, f"unit number {exc} not in the rebuilt cards"))
            continue
        stats["filled"] += 1
        stats["edges"] += len(edges)
        if write:
            store.save(report.model_copy(update={"edges": edges}))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--write", action="store_true", help="save the filled reports (default: only count)")
    parser.add_argument("--force", action="store_true", help="also refill a report that already has edges")
    args = parser.parse_args()
    print(backfill(args.db_path, write=args.write, force=args.force))


if __name__ == "__main__":
    main()
