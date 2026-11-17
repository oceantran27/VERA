"""Tests for scripts/nugget_eval.py: plan-only mode, controls and statistics; no LLM call (real saved reports skip when absent)."""
from pathlib import Path

import pytest

from scripts import nugget_eval
from scripts.nugget_eval import JudgeAnswer, Judgment, compare, holm, judge_check, judge_prompt, mismatched, nugget_prompt
from scripts.ref_metrics import load_texts

DATA = Path("data/oarw/test_50")
needs_reports = pytest.mark.skipif(not (DATA / "human.db").exists(), reason="saved human reports absent")


def test_holm_adjusts_in_order_and_stays_monotone():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def test_judge_check_needs_every_id_once():
    check = judge_check(2)
    assert check(JudgeAnswer(judgments=[Judgment(id=1, present=True), Judgment(id=2, present=False)])) is None
    assert check(JudgeAnswer(judgments=[Judgment(id=1, present=True)])) is not None
    assert check(JudgeAnswer(judgments=[Judgment(id=1, present=True), Judgment(id=1, present=True)])) is not None


def test_compare_pairs_targets_and_skips_controls_in_holm():
    rows = {"vera": [[True, True]] * 7, "other": [[True, False]] * 7, "mismatch": [[False, False]] * 7}
    arms = {a: {q: {"present": flags, "words": 100} for q, flags in zip("abcdefg", data)} for a, data in rows.items()}
    report = compare({"arms": arms}, "vera")
    assert report["vera"]["mean_share"] == 1.0 and report["other"]["mean_share"] == 0.5
    assert "holm_p_vs_baseline" in report["other"] and "holm_p_vs_baseline" not in report["mismatch"]
    assert report["other"]["targets_baseline_higher"] == 7


@needs_reports
def test_prompts_and_mismatch_control_on_real_texts():
    human = load_texts(str(DATA / "human.db"))
    other = mismatched(human)
    assert set(other) == set(human) and all(other[q] != human[q] for q in human)
    question = sorted(human)[0]
    assert "<<" not in nugget_prompt(human[question]) and "<<" not in judge_prompt(human[question], ["one", "two"])
    assert "2. two" in judge_prompt(human[question], ["one", "two"])


@needs_reports
def test_plan_only_makes_no_llm_call(monkeypatch, tmp_path, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("an LLM call was made without --run")

    monkeypatch.setattr(nugget_eval, "call_json", boom)
    result = nugget_eval.run(str(DATA / "human.db"), {"vera": str(DATA / "vera-v9-r2.db")}, "", "", str(tmp_path / "r.json"), execute=False)
    assert result == {} and "plan only" in capsys.readouterr().out
