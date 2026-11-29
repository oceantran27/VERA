"""Tests for scripts/group_pairs_check.py on the saved real reports and the real blind sheets (skipped when absent)."""
from pathlib import Path

import pytest

from scripts.group_pairs_check import fisher_two_sided, majority, read_labels, sentence_rows, split_complete, summarise

DATA = Path("data/oarw/test_50")
DB = DATA / "vera-q-r1.db"
SHEETS = [DATA / f"handread_graph_v2_r{n}" for n in (1, 2, 3)]

needs_data = pytest.mark.skipif(not (DB.exists() and all(p.exists() for p in SHEETS)), reason="saved reports or sheets absent")


def test_majority_takes_two_equal_labels_and_the_middle_one_when_all_differ():
    assert majority(["supported", "supported", "over_attribution"]) == "supported"
    assert majority(["supported", "over_attribution", "unsupported"]) == "over_attribution"


def test_fisher_matches_a_known_table():
    assert fisher_two_sided(3, 1, 1, 3) == pytest.approx(0.4857142857, abs=1e-9)
    assert fisher_two_sided(5, 5, 5, 5) == pytest.approx(1.0)


@needs_data
def test_every_read_vera_sentence_is_matched_and_the_classes_partition_the_joined_relations():
    labels = read_labels(SHEETS, "vera")
    assert len(labels) == 255 and all(len(v) == 3 for v in labels.values())
    rows = sentence_rows(str(DB), labels)
    assert len(rows) == len(labels)
    complete, incomplete = split_complete(rows)
    joined = [r for r in rows if r["relation"] in ("support", "alternative")]
    assert len(complete) + len(incomplete) == len(joined)
    assert all(r["judged"] <= r["pairs"] for r in rows)
    # a sentence of a pair relation cites exactly two papers and its edge exists
    assert all(r["papers"] == 2 and r["judged"] == 1 for r in rows if r["relation"] in ("conflict", "builds_on"))
    result = summarise(rows)
    assert result["complete_supported"] <= result["complete"] and result["incomplete_supported"] <= result["incomplete"]
