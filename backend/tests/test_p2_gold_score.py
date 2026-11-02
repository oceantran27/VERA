from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))
import p2_gold_score  # noqa: E402

GOLD = BACKEND / "app" / "evaluation" / "data" / "handread" / "p2_gold_q04.csv"
EXTRA = BACKEND / "app" / "evaluation" / "data" / "handread" / "p2_gold_q04_extra.csv"
_AS_PREDICTION = {"KEEP_TASK": "KEEP_TASK", "KEEP_METHOD": "KEEP_METHOD", "FAMILY": "FAMILY", "REJECT": "REJECT"}


def _gold() -> list[dict]:
    if not GOLD.exists() or not EXTRA.exists():
        pytest.skip("gold sheets not available")
    return p2_gold_score.load_gold(str(GOLD)) + p2_gold_score.load_gold(str(EXTRA))


def _prediction(row: dict, verdict: str) -> dict:
    return {"paper_id": row["paper_id"], "string": row["string"], "p2_type": row["p2_type"], "verdict": verdict}


def test_every_gold_verdict_is_one_of_the_four_labels_and_equal_keys_have_one_verdict():
    gold = _gold()
    assert {row["final_verdict"] for row in gold} <= set(_AS_PREDICTION)
    verdicts: dict[tuple, set] = {}
    for r in gold:  # the model writes a term in two casings in one paper; the scorer matches them as one
        verdicts.setdefault((r["paper_id"], p2_gold_score._key(r["string"]), r["p2_type"]), set()).add(r["final_verdict"])
    assert all(len(v) == 1 for v in verdicts.values())


def test_predicting_the_gold_verdicts_scores_perfectly():
    gold = _gold()
    result = p2_gold_score.score(gold, [_prediction(r, r["final_verdict"]) for r in gold])
    assert result["precision_admitted"] == result["recall_keep"] == 1.0
    assert result["junk_admitted_rate"] == result["lost_concept_rate"] == result["wrong_type_rate"] == 0.0
    assert result["produced_but_not_in_gold"] == 0


def test_a_variant_that_produces_nothing_loses_every_concept_and_admits_nothing():
    gold = _gold()
    result = p2_gold_score.score(gold, [])
    assert result["admitted"] == 0 and result["precision_admitted"] is None
    assert result["lost_concept_rate"] == 1.0 and result["recall_keep"] == 0.0


def test_keeping_every_first_pass_mention_admits_the_junk_and_the_families():
    gold = _gold()
    result = p2_gold_score.score(gold, [_prediction(r, "KEEP_" + r["p2_type"].upper()) for r in gold])
    junk = sum(1 for r in gold if r["final_verdict"] in ("REJECT", "FAMILY"))
    assert result["admitted"] == len(gold) and result["lost_concept_rate"] == 0.0
    assert result["junk_admitted_rate"] == round(junk / len(gold), 3) > 0.2
