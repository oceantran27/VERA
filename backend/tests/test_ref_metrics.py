"""Tests for scripts/ref_metrics.py on the saved real reports (skipped when absent); the metric functions need rouge-score and
sacrebleu, which are not in requirements, so only the text preparation and loading are tested here."""
from pathlib import Path

import pytest

from scripts.ref_metrics import load_texts, prepare

DATA = Path("data/oarw/test_50")
HUMAN = DATA / "human.db"
ARM = DATA / "vera-v9-r2.db"

needs_reports = pytest.mark.skipif(not (HUMAN.exists() and ARM.exists()), reason="saved human and vera reports absent")


def test_prepare_removes_headings_references_and_citation_marks():
    text = "## Intro\n\nStudies [R1][R2] show it [R3, R4]. [R5] argue more.\n\n## References\n\n- [R1] Title"
    assert prepare(text) == "Studies show it . argue more."


@needs_reports
def test_prepared_real_reports_hold_only_prose():
    for path in (HUMAN, ARM):
        texts = load_texts(str(path))
        assert len(texts) == 50 and all(texts.values())
        for text in texts.values():
            assert "[R" not in text and "#" not in text and "References" not in text and "  " not in text
    assert set(load_texts(str(HUMAN))) == set(load_texts(str(ARM)))
