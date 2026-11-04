"""Admission `reason` ablation (scripts/admission_ablation.py). Units and mentions are the saved Q04 run; the judge is
replaced by a stub that answers with the hand-labelled gold verdicts of the same strings (the LLM call is the only stub)."""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import admission_ablation as aa  # noqa: E402
import p2_gold_score  # noqa: E402
from app.config import Settings  # noqa: E402
from app.services.mention_admission import ADMISSION_PROMPT, render_admission_prompt, term_key  # noqa: E402

DB = BACKEND / aa.DB
pytestmark = pytest.mark.skipif(not DB.exists(), reason="saved Q04 run (data/bench_vera-core_q04_new_prompts.db) is not available")


@pytest.fixture(scope="module")
def q04():
    return aa.load_input(str(DB))


@pytest.fixture(scope="module")
def gold():
    rows = []
    for path in aa.GOLD:
        rows += p2_gold_score.load_gold(str(BACKEND / path))
    return rows


def gold_judge(gold_rows):
    by_string = {term_key(r["string"]): r["final_verdict"].replace("KEEP_", "") for r in gold_rows}
    prompts: list[str] = []

    def llm(prompt: str) -> str:
        prompts.append(prompt)
        items = json.loads(prompt.split("### INPUT\n", 1)[1])
        with_reason = '"reason": "<at most 8 words>"' in prompt
        out = []
        for item in items:
            verdict = by_string.get(term_key(item["term"]), "METHOD")
            row = {"id": item["id"], "verdict": verdict}
            if with_reason:
                row = {"id": item["id"], "reason": "gold", "verdict": verdict}
            out.append(row)
        return json.dumps(out)

    return llm, prompts


def test_the_variants_differ_only_in_the_reason_lines() -> None:
    assert render_admission_prompt(True) == ADMISSION_PROMPT
    plain = render_admission_prompt(False)
    assert '"reason"' not in plain
    changed = [
        line[1:]
        for line in difflib.unified_diff(ADMISSION_PROMPT.splitlines(), plain.splitlines(), lineterm="", n=0)
        if line[:1] in "+-" and not line.startswith(("---", "+++"))
    ]
    assert changed and all(("reason" in line) or ("verdict" in line) or line.startswith("Output ONLY a JSON array, one object per id") for line in changed)
    assert len([l for l in changed if l.strip().startswith('{"id"')]) == 12  # six answers, each once removed and once added


def test_a_run_per_condition_is_recorded_and_resumes(q04, gold, tmp_path) -> None:
    question, units = q04
    llm, prompts = gold_judge(gold)
    path = tmp_path / "q04.jsonl"
    new = aa.run_phase(question, units, Settings(llm_api_key="k"), path, repeats=2, seed=1, llm=llm)
    assert sorted((r["condition"], r["repeat"]) for r in new) == sorted((c, n) for c in aa.CONDITIONS for n in (1, 2))
    assert all(r["diagnostics"]["failed_batches"] == 0 and r["decisions"] for r in new)
    assert any('"reason"' in p for p in prompts) and any('"reason"' not in p.split("### INPUT")[0] for p in prompts)
    assert aa.run_phase(question, units, Settings(llm_api_key="k"), path, repeats=2, seed=1, llm=llm) == []


def test_scoring_against_the_gold_sheet_and_stability(q04, gold, tmp_path) -> None:
    question, units = q04
    llm, _ = gold_judge(gold)
    records = aa.run_phase(question, units, Settings(llm_api_key="k"), tmp_path / "q04.jsonl", repeats=2, seed=1, llm=llm)
    summary = aa.analyze_records(units, records, gold)
    assert summary["runs"] == {"with_reason": 2, "no_reason": 2}
    for condition in aa.CONDITIONS:  # a judge that returns the gold verdicts has no wrong type among the strings it knows
        assert summary["metrics"]["wrong_type_rate"][condition]["mean"] == 0.0
        assert summary["stability"][condition]["terms_with_different_verdict"] == 0
    assert summary["agreement_between_conditions_repeat1"]["terms"] == summary["agreement_between_conditions_repeat1"]["identical_verdict"]


def test_dry_run_counts_the_calls(q04) -> None:
    question, units = q04
    summary = aa.dry_run(question, units, repeats=3)
    assert summary["runs"] == 6 and summary["llm_calls"] == 6 * summary["calls_per_run"]
    assert summary["first_batch_prompt_chars"]["no_reason"] < summary["first_batch_prompt_chars"]["with_reason"]
