"""Tests for scripts/blind_compare.py on the saved real reports and the author's real labelled sheet (skipped when absent)."""
import csv
from pathlib import Path

import pytest

from scripts.blind_compare import (
    analyse, analyse_readings, build, clopper_pearson, fisher_two_sided, fleiss_kappa, gwet_ac1, majority_label, wilcoxon_signed_rank,
)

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


def test_majority_label_and_fleiss_kappa_basic_properties():
    assert majority_label(["supported", "supported", "unsupported"]) == "supported"
    assert majority_label(["unsupported", "supported", "over_attribution"]) == "over_attribution"  # middle in SEVERITY
    assert majority_label(["connective_only", "unsupported", "supported"]) == "connective_only"
    same = [["supported"] * 3, ["over_attribution"] * 3, ["supported"] * 3, ["unsupported"] * 3]
    assert fleiss_kappa(same) == pytest.approx(1.0)
    assert gwet_ac1(same) == pytest.approx(1.0)
    # a very common label depresses kappa but not AC1 (5 of 6 items agree on the common label)
    skew = [["supported", "supported"]] * 9 + [["supported", "over_attribution"]]
    assert gwet_ac1(skew) > 0.8 > fleiss_kappa(skew)
    assert fleiss_kappa([["supported", "over_attribution", "unsupported"]] * 3 + same) < 1.0


FRAME = DATA / "handread_veraq"
needs_frame_sheet = pytest.mark.skipif(not (FRAME / "sheet.csv").exists(), reason="labelled frame sheet absent")


@needs_frame_sheet
def test_analyse_readings_on_the_real_frame_sheet(tmp_path):
    """Three copies of the author's real labelled sheet must agree perfectly and reproduce `analyse` exactly."""
    dirs = []
    for i in range(3):
        d = tmp_path / f"r{i}"
        d.mkdir()
        (d / "sheet.csv").write_bytes((FRAME / "sheet.csv").read_bytes())
        (d / "key.csv").write_bytes((FRAME / "key.csv").read_bytes())
        dirs.append(str(d))
    res = analyse_readings(dirs, "vera_q", "vera_core")
    single = analyse(str(FRAME), "vera_q", "vera_core", str(QUESTIONS))
    assert res["readings"] == 3 and res["distinct"] == 504
    assert res["fleiss_kappa"] == pytest.approx(1.0) and res["ac1"] == pytest.approx(1.0) and res["all_agree"] == 1.0
    assert all(p["agree"] == 1.0 for p in res["pairs"])
    for arm in ("vera_q", "vera_core"):
        assert res["majority"]["arms"][arm]["supported"] == single["arms"][arm]["supported"]
        assert res["majority"]["arms"][arm]["n"] == single["arms"][arm]["n"]
    assert res["majority"]["fisher_p"] == pytest.approx(single["fisher_p"])
    # the Wilcoxon p is a Monte-Carlo estimate (200,000 draws, standard error about 0.001), so only its size is compared
    assert res["majority"]["paired"]["wilcoxon_p"] == pytest.approx(single["paired"]["wilcoxon_p"], abs=3e-3)
    assert res["majority"]["rule"] == "not shown"
    # identical judges: leaving one out keeps every sentence and gives the majority result
    assert [l["kept"] for l in res["leave_one_out"]] == [504, 504, 504]
    assert all(l["test"]["arms"] == res["majority"]["arms"] for l in res["leave_one_out"])
