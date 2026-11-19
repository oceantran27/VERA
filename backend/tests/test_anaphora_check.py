"""Tests for scripts/anaphora_check.py on the saved real 50-target reports (skipped when absent)."""
from pathlib import Path

import pytest

from scripts.anaphora_check import dangling_units, first_word, opener_kind, scan

V9 = Path("data/oarw/test_50/vera-v9-r2.db")
V10 = Path("data/oarw/test_50/vera-5le-r1.db")


def test_opener_kind_reads_the_first_word_only():
    assert opener_kind("This method improves recall.") == "pointing"
    assert opener_kind("  It is trained on text.") == "pointing"
    assert opener_kind("However, the model fails.") == "connective"
    assert opener_kind("The method of this paper is new.") == ""
    assert first_word("") == ""


def test_a_pointing_sentence_is_dangling_only_without_its_predecessor():
    units = {
        "s1.1": {"sentence_id": 1, "text": "We build a parser."},
        "s2.1": {"sentence_id": 2, "text": "This parser is fast."},
        "s3.1": {"sentence_id": 3, "text": "It is open source."},
    }
    assert dangling_units(["s2.1"], units) == ["s2.1"]
    assert dangling_units(["s1.1", "s2.1"], units) == []
    assert dangling_units(["s1.1"], units) == []  # the first sentence has no predecessor
    assert dangling_units(["s3.1"], units) == ["s3.1"]


@pytest.mark.skipif(not (V9.exists() and V10.exists()), reason="saved vera-v9-r2 and vera-5le-r1 reports absent")
def test_scan_counts_every_end_of_every_edge_of_the_saved_arms():
    for path, ends in ((V9, 892), (V10, 756)):
        result = scan(str(path))
        assert result["targets"] == 50
        assert result["total"]["ends"] == ends
        assert 0 <= result["total"]["dangling_ends"] <= ends
