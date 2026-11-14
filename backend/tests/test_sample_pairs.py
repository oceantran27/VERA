from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import pytest

from app.config import Settings
from app.store import SQLiteReportStore
from scripts.sample_pairs import (
    EXCLUDE_KEYWORDS,
    STRATA,
    assign_strata,
    build_pool,
    draw,
    section_pairs,
    touches_excluded,
    write_sheets,
)

DB = Path("data/oarw/test/lean-edge-r1.db")


def _reports(count: int):
    if not DB.exists():
        pytest.skip("saved OARelatedWork test run not available")
    store = SQLiteReportStore(str(DB))
    reports = [store.get(summary.id) for summary in sorted(store.list_reports(100), key=lambda s: s.question)[:count]]
    return [report for report in reports if report is not None and report.outline is not None]


def test_section_pairs_stay_inside_one_section_and_are_unique() -> None:
    for report in _reports(5):
        members = {section.name: set(section.paper_ids) for section in report.outline.sections}
        pairs = section_pairs(report)
        assert len({frozenset((a, b)) for _, a, b in pairs}) == len(pairs)
        assert all(a in members[name] and b in members[name] and a != b for name, a, b in pairs)


def test_pool_draw_and_sheet_on_real_reports(tmp_path: Path) -> None:
    reports = _reports(4)
    pool, dropped = build_pool(reports, EXCLUDE_KEYWORDS, Settings())

    assert pool and dropped >= 0
    assert all(-1.0 <= row["cosine"] <= 1.0 and row["stratum"] in STRATA for row in pool)
    by_stratum = Counter(row["stratum"] for row in pool)
    assert max(by_stratum.values()) - min(by_stratum.values()) <= len(pool) % 3 + 1

    sample = draw(pool, 6, 2, random.Random(1))
    assert len(sample) == 6
    assert max(Counter(row["report_id"] for row in sample).values()) <= 2
    assert [(r["report_id"], r["paper_a_id"], r["paper_b_id"]) for r in sample] == [
        (r["report_id"], r["paper_a_id"], r["paper_b_id"]) for r in draw(pool, 6, 2, random.Random(1))
    ]

    write_sheets(sample, {report.id: report for report in reports}, tmp_path, random.Random(1))
    with open(tmp_path / "sheet.csv", encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle))
    with open(tmp_path / "key.csv", encoding="utf-8", newline="") as handle:
        key = list(csv.DictReader(handle))
    assert len(sheet) == len(key) == 6
    assert all(row["label"] == "" and row["abstract_a"].startswith("1. ") and row["abstract_b"].startswith("1. ") for row in sheet)
    assert {row["row"] for row in sheet} == {row["row"] for row in key}
    assert all(row["paper_a_id"] != row["paper_b_id"] and row["label_a"].startswith("R") for row in key)


def test_keyword_filter_drops_pairs_on_an_example_topic() -> None:
    reports = _reports(2)
    paper = reports[0].papers[0]
    flagged = paper.model_copy(update={"title": "A study of low-rank adapters"})

    assert touches_excluded(flagged, EXCLUDE_KEYWORDS)
    assert not touches_excluded(paper.model_copy(update={"title": "x", "abstract": "y"}), EXCLUDE_KEYWORDS)
    names = assign_strata([0.1, 0.9, 0.5, 0.3, 0.7, 0.2])
    assert Counter(names) == {"low": 2, "mid": 2, "high": 2}
