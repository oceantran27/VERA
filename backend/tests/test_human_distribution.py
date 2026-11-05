"""Human-text citation distribution on the saved dev `human.db` (real data; skipped when absent)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import human_distribution as hd  # noqa: E402

DEV_DB = BACKEND / "data/oarw/sample/human.db"
pytestmark = pytest.mark.skipif(not DEV_DB.exists(), reason="dev human.db not generated")


def test_dev_distribution_matches_the_numbers_recorded_in_the_plan() -> None:
    stats = hd.summarize(hd.labels_per_cited_sentence(str(DEV_DB)))

    assert stats["targets"] == 10
    assert stats["cited_sentences"] == 71
    assert round(stats["pooled_multi_share"], 3) == 0.549
