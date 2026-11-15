"""Tests for scripts/blind_compare.py on the saved real reports and the author's real labelled sheet (skipped when absent)."""
import csv
from pathlib import Path

import pytest

from scripts.blind_compare import analyse, build, clopper_pearson, fisher_two_sided, wilcoxon_signed_rank

DATA = Path("data/oarw/test_50")
V7 = Path("data/oarw/test/vera-v7-r1.db")
V9 = DATA / "vera-v9-r2.db"
QUESTIONS = DATA / "questions.json"
LABELLED = DATA / "handread_v7v9"

needs_reports = pytest.mark.skipif(not (V7.exists() and V9.exists() and QUESTIONS.exists()), reason="saved v7/v9 reports absent")
needs_labels = pytest.mark.skipif(not (LABELLED / "sheet.csv").exists(), reason="labelled v7/v9 sheet absent")


def test_exact_interval_and_fisher_basic_properties():
    lo, hi = clopper_pearson(30, 60)
    assert lo < 0.5 < hi
    assert clopper_pearson(0, 10)[0] == 0.0 and clopper_pearson(10, 10)[1] == 1.0
    assert fisher_two_sided(10, 0, 0, 10) < 0.001
    assert fisher_two_sided(5, 5, 5, 5) == pytest.approx(1.0)
    assert wilcoxon_signed_rank([0.0, 0.0]) == 1.0


@needs_reports
def test_build_hides_arm_and_links_repeats(tmp_path):
    info = build({"v7": str(V7), "v9": str(V9)}, str(QUESTIONS), retest=30, seed=3, out_dir=str(tmp_path))
    sheet = list(csv.DictReader(open(tmp_path / "sheet.csv", encoding="utf-8-sig", newline="")))
    key = list(csv.DictReader(open(tmp_path / "key.csv", encoding="utf-8-sig", newline="")))
    assert len(sheet) == len(key) == info["rows"] == info["distinct"] + info["repeats"]
    assert sum(1 for k in key if k["repeat_of"]) == info["repeats"]
    for k in key:
        if k["repeat_of"]:
            assert sheet[int(k["row"]) - 1]["sentence"] == sheet[int(k["repeat_of"]) - 1]["sentence"]
    assert all(not r["label"] for r in sheet)
    assert {"v7", "v9"} <= set(info["arms"])
    # same seed, same sheet
    build({"v7": str(V7), "v9": str(V9)}, str(QUESTIONS), retest=30, seed=3, out_dir=str(tmp_path / "again"))
    assert (tmp_path / "sheet.csv").read_text(encoding="utf-8") == (tmp_path / "again" / "sheet.csv").read_text(encoding="utf-8")


@needs_reports
def test_build_samples_per_arm_with_a_cap_per_target(tmp_path):
    info = build({"v7": str(V7), "v9": str(V9)}, str(QUESTIONS), retest=5, seed=3, out_dir=str(tmp_path), per_arm=20, per_target=2)
    assert info["arms"] == {"v7": 20, "v9": 20} and info["repeats"] == 5 and info["rows"] == 45
    key = list(csv.DictReader(open(tmp_path / "key.csv", encoding="utf-8-sig", newline="")))
    from collections import Counter

    assert max(Counter((k["arm"], k["target"]) for k in key if not k["repeat_of"]).values()) <= 2
    build({"v7": str(V7), "v9": str(V9)}, str(QUESTIONS), retest=5, seed=3, out_dir=str(tmp_path / "again"), per_arm=20, per_target=2)
    assert (tmp_path / "sheet.csv").read_bytes() == (tmp_path / "again" / "sheet.csv").read_bytes()


@needs_labels
def test_analyse_on_the_authors_labelled_sheet():
    res = analyse(str(LABELLED), "v9", "v7", str(QUESTIONS))
    for arm in ("v9", "v7"):
        a = res["arms"][arm]
        assert sum(a["labels"].values()) == a["n"] and a["labels"].get("supported", 0) == a["supported"]
        assert a["ci95"][0] <= a["share"] <= a["ci95"][1]
    paired = res["paired"]
    assert paired["higher"] + paired["lower"] + paired["equal"] == paired["targets"]
    assert 0 <= paired["wilcoxon_p"] <= 1 and 0 <= res["fisher_p"] <= 1
    assert res["retest"]["agree"] <= res["retest"]["n"]
