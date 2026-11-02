from __future__ import annotations

import json
import sqlite3
import sys
from math import ceil
from pathlib import Path

import pytest

from app.config import Settings
from app.models import ResearchReport, SentenceUnit
from app.services import mention_admission as admission_module
from app.services.mention_admission import ADMISSION_BATCH_SIZE, admit_mentions, term_key

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))
import p2_gold_score  # noqa: E402

GOLD = BACKEND / "app" / "evaluation" / "data" / "handread" / "p2_gold_q04.csv"
RUN = BACKEND / "data" / "bench_vera-core_q04_new_prompts.db"
QUESTION = "What deep learning methods are used for aspect-based sentiment analysis of product reviews?"
_ORACLE = {"KEEP_TASK": "TASK", "KEEP_METHOD": "METHOD", "FAMILY": "FAMILY", "REJECT": "REJECT"}


def _real_units() -> list[SentenceUnit]:
    """The P0c-P2 output of the saved Q04 run (the input of the admission step); skipped when the run is absent."""
    if not RUN.exists() or not GOLD.exists():
        pytest.skip("saved Q04 run or its gold sheet not available")
    report = ResearchReport.model_validate_json(sqlite3.connect(RUN).execute("select payload from reports").fetchone()[0])
    return report.units


def _settings() -> Settings:
    return Settings(llm_api_key="test-key")


class OracleLLM:
    """Answers each prompt with the author's gold verdict of every term (a plumbing check, not a model)."""

    def __init__(self):
        gold = p2_gold_score.load_gold(str(GOLD))
        self.verdict = {(r["p2_type"], term_key(r["string"])): _ORACLE[r["final_verdict"]] for r in gold}
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        items = json.loads(prompt.split("### INPUT\n", 1)[1])
        return json.dumps(
            [
                {"id": i["id"], "reason": "gold", "verdict": self.verdict[(i["extracted_as"], term_key(i["term"]))]}
                for i in items
            ]
        )


def _as_predictions(units: list[SentenceUnit]) -> list[dict]:
    """One prediction per gold row: the verdict the admitted units give to that mention (dropped = REJECT)."""
    gold = p2_gold_score.load_gold(str(GOLD))
    by_unit = {(u.paper_id, u.unit_id): u for u in units}
    out = []
    for row in gold:
        unit = by_unit[(row["paper_id"], row["unit_id"])]
        kinds = {m.entity_type for m in unit.mentions if m.text == row["string"]}
        verdict = "REJECT"
        if kinds & {"Task"}:
            verdict = "KEEP_TASK"
        elif kinds & {"Method"}:
            verdict = "KEEP_METHOD"
        elif kinds & {"Family"}:
            verdict = "FAMILY"
        out.append({"paper_id": row["paper_id"], "string": row["string"], "p2_type": row["p2_type"], "verdict": verdict})
    return out


def test_gold_verdicts_applied_to_the_real_units_give_a_perfect_score():
    units = _real_units()
    result = admit_mentions(units, QUESTION, _settings(), llm=OracleLLM())

    score = p2_gold_score.score(p2_gold_score.load_gold(str(GOLD)), _as_predictions(result.units))
    assert score["precision_admitted"] == 1.0 and score["recall_keep"] == 1.0
    assert score["junk_admitted_rate"] == 0.0 and score["lost_concept_rate"] == 0.0 and score["wrong_type_rate"] == 0.0
    assert score["family_precision"] == 1.0 and score["family_recall"] == 1.0
    assert not result.warnings and result.diagnostics["unjudged"] == 0


def test_admission_keeps_every_span_verbatim_and_only_changes_task_and_method_mentions():
    units = _real_units()
    result = admit_mentions(units, QUESTION, _settings(), llm=OracleLLM())

    assert [u.unit_id for u in result.units] == [u.unit_id for u in units]
    for before, after in zip(units, result.units):
        for mention in after.mentions:
            assert after.text[mention.span[0] : mention.span[1]] == mention.text
        other_before = [m for m in before.mentions if m.entity_type not in ("Task", "Method")]
        assert [m for m in after.mentions if m.entity_type not in ("Task", "Method", "Family")] == other_before
    types = {m.entity_type for u in result.units for m in u.mentions}
    assert "Family" in types


def test_calls_are_batches_of_distinct_terms_with_the_question_and_examples_from_different_papers():
    units = _real_units()
    llm = OracleLLM()
    result = admit_mentions(units, QUESTION, _settings(), llm=llm)

    candidates = result.diagnostics["candidates"]
    assert len(llm.prompts) == ceil(candidates / ADMISSION_BATCH_SIZE) == result.diagnostics["calls"]
    for prompt in llm.prompts:
        assert QUESTION in prompt
        items = json.loads(prompt.split("### INPUT\n", 1)[1])
        assert 1 <= len(items) <= ADMISSION_BATCH_SIZE
        for item in items:
            assert 1 <= len(item["examples"]) <= admission_module.ADMISSION_EXAMPLES
            assert all("[[" in example for example in item["examples"])
    assert candidates < sum(1 for u in units for m in u.mentions if m.entity_type in ("Task", "Method"))  # strings, not mentions


def test_terms_the_model_did_not_judge_keep_their_first_pass_type():
    units = _real_units()
    oracle = OracleLLM()

    def only_first_of_each_batch(prompt: str) -> str:
        return json.dumps(json.loads(oracle(prompt))[:1])

    result = admit_mentions(units, QUESTION, _settings(), llm=only_first_of_each_batch)

    assert result.diagnostics["unjudged"] == result.diagnostics["candidates"] - result.diagnostics["calls"]
    assert result.warnings and "keep their first-pass type" in result.warnings[0]
    before = sorted((m.text, m.entity_type) for u in units for m in u.mentions if m.entity_type in ("Task", "Method"))
    after = [(m.text, m.entity_type) for u in result.units for m in u.mentions if m.entity_type in ("Task", "Method", "Family")]
    assert len(after) > len(before) * 0.5  # most mentions are untouched; only the judged ones can change or go


def test_a_batch_that_stays_unusable_changes_nothing_and_warns_once_per_batch():
    units = _real_units()
    calls: list[str] = []

    def garbage(prompt: str) -> str:
        calls.append(prompt)
        return "I cannot help with that"

    result = admit_mentions(units, QUESTION, _settings(), llm=garbage)

    assert [u.mentions for u in result.units] == [u.mentions for u in units]
    assert len(calls) == result.diagnostics["calls"] * admission_module.ADMISSION_ATTEMPTS
    assert result.diagnostics["failed_batches"] == result.diagnostics["calls"] == len(result.warnings)
