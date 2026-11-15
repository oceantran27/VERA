from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.models import EdgeDraft, EdgesDraft
from app.store import SQLiteReportStore
from scripts.p3_eval import LABELS, compare, metrics, pool_shares, predict_rows, read_rows, run_planner, sign_test, wilson
from scripts.sample_pairs import section_pairs

DB = Path("data/oarw/test/lean-edge-r1.db")
SHEET = Path("data/oarw/test/pair_sample/sheet.csv")
KEY = Path("data/oarw/test/pair_sample/key.csv")
CACHE = Path("data/edge_plans.json")

pytestmark = pytest.mark.skipif(
    not (DB.exists() and SHEET.exists() and KEY.exists()), reason="the saved test run or the labelled pair sample is not available"
)


@pytest.fixture(scope="module")
def reports():
    store = SQLiteReportStore(str(DB))
    found = [store.get(summary.id) for summary in sorted(store.list_reports(100), key=lambda s: s.question)]
    return [report for report in found if report is not None and report.outline is not None]


@pytest.fixture(scope="module")
def rows():
    return read_rows(SHEET, KEY)


def _constant(rows: list[dict], label: str) -> list[dict]:
    return [dict(row, pred=label) for row in rows]


def test_the_labelled_sheet_joins_its_key(rows, reports) -> None:
    ids = {report.id for report in reports}
    assert len(rows) == 45
    assert all(row["gold"] in LABELS and row["report_id"] in ids for row in rows)
    assert all(row["gold"] != "builds_on" or row["later"] in {"A", "B"} for row in rows)


def test_a_plan_only_run_counts_the_calls_and_leaves_the_cache_alone(reports) -> None:
    before = CACHE.stat().st_mtime if CACHE.exists() else None
    predictions, positions, stats = run_planner(reports[:3], None, run=False)  # no cache: every cluster needs a call
    run_planner(reports[:3], str(CACHE), run=False)  # the real cache is only read, never written

    assert stats["clusters"] == stats["calls"] > 0 and stats["cached"] == 0 and stats["prompt_chars"] > 0
    assert all(not found for found in predictions.values())
    assert (CACHE.stat().st_mtime if CACHE.exists() else None) == before
    for report in reports[:3]:  # positions run 1..k per paper and cover every unit of the cards
        per_paper: dict[str, list[int]] = {}
        for paper_id, position in positions[report.id].values():
            per_paper.setdefault(paper_id, []).append(position)
        assert all(sorted(found) == list(range(1, len(found) + 1)) for found in per_paper.values())


def _scripted_edge(prompt: str, relation: str) -> EdgesDraft:
    """One edge between the first two papers of the cluster in the prompt, with the first sentence of each as its evidence."""
    cards = re.findall(r'"label": "(R\d+)".*?"id": (\d+)', prompt.split("### INPUT")[1], re.S)
    (a, a_sentence), (b, b_sentence) = cards[0], cards[1]
    return EdgesDraft(edges=[EdgeDraft(a=a, b=b, relation=relation, a_sentence=int(a_sentence), b_sentence=int(b_sentence))])


def test_a_scripted_answer_becomes_the_predicted_label_of_its_pair(reports, rows) -> None:
    def extract(prompt: str) -> EdgesDraft:
        return _scripted_edge(prompt, "alternative")

    used = reports[:4]
    predictions, positions, stats = run_planner(used, None, run=False, extractor=extract)

    expected: dict[str, set[frozenset]] = {}
    for report in used:
        rank = {paper.id: position for position, paper in enumerate(report.papers)}
        pairs = set()
        for section in report.outline.sections:
            if len(section.paper_ids) >= 2:
                first, second = sorted(section.paper_ids, key=rank.__getitem__)[:2]
                pairs.add(frozenset((first, second)))
        expected[report.id] = pairs
    assert {report_id: set(found) for report_id, found in predictions.items()} == expected

    scored = predict_rows([row for row in rows if row["report_id"] in expected], predictions, positions)
    for row in scored:
        is_edge = frozenset((row["paper_a_id"], row["paper_b_id"])) in expected[row["report_id"]]
        assert row["pred"] == ("alternative" if is_edge else "neutral")
    shares = pool_shares(used, predictions)
    assert shares["counts"].get("alternative", 0) == sum(len(pairs) for pairs in expected.values())
    assert shares["pairs"] == sum(len(section_pairs(report)) for report in used)


def test_metrics_of_a_constant_predictor_match_the_gold_counts(rows) -> None:
    result = metrics(_constant(rows, "neutral"))
    gold = {label: sum(row["gold"] == label for row in rows) for label in LABELS}

    assert result["accuracy"]["correct"] == gold["neutral"]
    assert result["baselines"]["always_neutral"] == round(gold["neutral"] / len(rows), 4)
    assert result["baselines"]["always_alternative"] == round(gold["alternative"] / len(rows), 4)
    assert all(sum(result["confusion"][label].values()) == gold[label] for label in LABELS)
    assert result["per_label"]["neutral"]["recall"] == 1.0 and result["per_label"]["support"]["precision"] is None
    assert result["related_or_not"]["correct"] == gold["neutral"]
    assert not result["per_label"]["conflict"]["interpretable"]  # too few gold pairs


def test_compare_counts_the_rows_only_one_file_gets_right(rows) -> None:
    first = {"meta": {"mode": "a"}, "rows": _constant(rows, "neutral")}
    second = {"meta": {"mode": "b"}, "rows": _constant(rows, "alternative")}
    result = compare(first, second)

    assert result["only_a_right"] + result["only_b_right"] + result["both_right"] + result["both_wrong"] == len(rows)
    assert result["only_a_right"] == sum(row["gold"] == "neutral" for row in rows)
    assert result["only_b_right"] == sum(row["gold"] == "alternative" for row in rows)
    assert compare(first, first)["sign_test_p"] == 1.0 and compare(first, first)["label_changed"] == 0


def test_the_sign_test_and_the_interval_are_the_exact_formulas() -> None:
    assert sign_test(0, 0) == 1.0 and sign_test(5, 5) == 1.0
    assert sign_test(0, 5) == pytest.approx(2 * (1 / 32))
    low, high = wilson(22, 45)
    assert low < 22 / 45 < high and wilson(0, 0) is None


def test_rare_label_pairs_are_exported_blind_and_only_from_a_complete_cache(reports, tmp_path, monkeypatch) -> None:
    import csv
    import random
    import sys

    from scripts import p3_eval
    from scripts.sample_pairs import EXCLUDE_KEYWORDS, touches_excluded, write_sheets

    def extract(prompt: str) -> EdgesDraft:
        return _scripted_edge(prompt, "support")

    used = reports[:3]
    predictions, _, _ = run_planner(used, None, run=False, extractor=extract)
    pooled = p3_eval.rare_rows(used, predictions)
    kept = {(row["report_id"], frozenset((row["paper_a_id"], row["paper_b_id"]))) for row in pooled}
    papers = {report.id: {paper.id: paper for paper in report.papers} for report in used}
    total = 0
    for report_id, found in predictions.items():
        for pair in found:
            total += 1
            touched = any(touches_excluded(papers[report_id][paper_id], EXCLUDE_KEYWORDS) for paper_id in pair)
            assert ((report_id, pair) in kept) == (not touched)
    assert pooled and len(pooled) <= total and all(row["stratum"] == "support" for row in pooled)

    write_sheets(pooled, {report.id: report for report in used}, tmp_path, random.Random(1))
    with open(tmp_path / "sheet.csv", encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle))
    assert len(sheet) == len(pooled) and all(row["label"] == "" for row in sheet)
    assert "support" not in " ".join(" ".join(row.values()) for row in sheet if row["label"]) and "stratum" not in sheet[0]

    argv = ["p3_eval.py", "--db", str(DB), "--sheet", str(SHEET), "--key", str(KEY), "--export-rare", str(tmp_path / "rare"), "--cache", str(tmp_path / "empty_cache.json")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="cache does not answer"):  # an empty cache answers no cluster
        p3_eval.main()
    monkeypatch.setattr(sys, "argv", argv + ["--run"])
    with pytest.raises(SystemExit):  # --export-rare never makes calls
        p3_eval.main()
