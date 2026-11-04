"""Helpers of scripts/outline_reparse_check.py on the real prompt examples and the saved dev outlines."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import outline_reparse_check as orc  # noqa: E402
from app.services import outline as outline_module  # noqa: E402
from rationale_ablation import load_reports  # noqa: E402


def test_brackets_before_the_json_are_detected_in_the_prompt_examples() -> None:
    body = outline_module.PAPER_ASSIGNMENT_PROMPT.split("### 7. EXAMPLES", 1)[1].split("### 8.", 1)[0]
    answers = [chunk.split("\n", 1)[1].strip() for chunk in body.split("Example ")[1:]]
    assert [orc.brackets_before_json(a) for a in answers] == [False, True, False]
    assert orc.brackets_before_json('[{"primary_section": "A", "secondary_sections": []}]') is False


@pytest.mark.skipif(not (BACKEND / orc.DB).exists(), reason="saved OARW dev reports are not available")
def test_an_outline_compared_with_itself_has_no_difference() -> None:
    report = next(r for r in load_reports(str(BACKEND / orc.DB), limit=3) if r.outline)
    result = orc.compare(report.outline, report.outline)
    assert result["same_sections"] and result["primary_changed"] == 0 and result["papers"] == len(report.outline.assignments)
