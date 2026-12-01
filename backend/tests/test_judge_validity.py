import csv
from collections import Counter
from pathlib import Path

import pytest

from scripts.judge_validity import DATA, build, build_single, score

SINGLE = Path("data/oarw/test_50/handread_single")

needs_data = pytest.mark.skipif(not DATA.exists(), reason="AttributionBench test split absent")


@needs_data
def test_build_is_balanced_blind_and_reproducible(tmp_path):
    meta = build(20, 7, str(tmp_path / "a"))
    build(20, 7, str(tmp_path / "b"))
    assert meta["drawn"] == 80
    key = list(csv.DictReader(open(tmp_path / "a" / "judge1" / "key.csv", encoding="utf-8")))
    assert Counter(k["human"] for k in key) == {"attributable": 40, "not attributable": 40}
    assert set(Counter(k["source"] for k in key).values()) == {20}
    sheet = (tmp_path / "a" / "judge1" / "sheet.csv").read_text(encoding="utf-8-sig")
    assert "attributable" not in sheet.split("\n", 1)[0] and "human" not in sheet.split("\n", 1)[0]
    assert (tmp_path / "a" / "judge1" / "sheet.csv").read_bytes() == (tmp_path / "b" / "judge1" / "sheet.csv").read_bytes()
    k2 = list(csv.DictReader(open(tmp_path / "a" / "judge2" / "key.csv", encoding="utf-8")))
    assert [k["id"] for k in key] != [k["id"] for k in k2]  # each judge has its own order


@needs_data
def test_score_with_the_human_label_as_judge_is_perfect(tmp_path):
    """Arithmetic check only: a judge that copies the real human label must score 1.0 and no leniency."""
    build(20, 7, str(tmp_path))
    dirs = []
    for j in (1, 2, 3):
        d = tmp_path / f"judge{j}"
        rows = list(csv.DictReader(open(d / "sheet.csv", encoding="utf-8-sig", newline="")))
        key = list(csv.DictReader(open(d / "key.csv", encoding="utf-8", newline="")))
        for r, k in zip(rows, key):
            r["label"] = "supported" if k["human"] == "attributable" else "over_attribution"
            r["note"] = "x"
        with open(d / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        dirs.append(str(d))
    res = score(dirs)
    for name in ("judge1", "judge2", "judge3", "majority"):
        assert res[name]["all"]["balanced_accuracy"] == pytest.approx(1.0)
        assert res[name]["all"]["leniency"] == pytest.approx(0.0)
        assert res[name]["all"]["kappa"] == pytest.approx(1.0)


@pytest.mark.skipif(not (SINGLE / "sheet.csv").exists(), reason="single-sentence sheet absent")
def test_build_single_hides_labels_and_keeps_the_sentences(tmp_path):
    out = build_single(str(SINGLE), str(tmp_path), 3)
    src = list(csv.DictReader(open(SINGLE / "sheet.csv", encoding="utf-8-sig", newline="")))
    assert out["rows"] == len(src)
    for j in (1, 2, 3):
        rows = list(csv.DictReader(open(tmp_path / f"judge{j}" / "sheet.csv", encoding="utf-8-sig", newline="")))
        assert list(rows[0].keys()) == ["row", "sentence", "cited_papers", "label", "note"]
        assert all(r["label"] == "" for r in rows)
        assert sorted(r["sentence"] for r in rows) == sorted(r["sentence"] for r in src)
