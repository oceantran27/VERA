"""Rationale ablation (scripts/rationale_ablation.py). The papers, units, concepts and outline are the saved output of a
real VERA-Core run on the OARelatedWork dev targets (`data/oarw/sample`, not in git); only the two LLM calls are replaced
by stubs that read the real cards and plan they are given."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import rationale_ablation as ra  # noqa: E402
from app.config import Settings  # noqa: E402
from app.models import GroupPlanDraft, GroupPlanItemDraft  # noqa: E402
from app.services.group_plan import _build_group_plan_prompt  # noqa: E402
from tests import real_reports  # noqa: E402

DB = BACKEND / ra.PHASE_DB["dev"]
pytestmark = pytest.mark.skipif(not DB.exists(), reason="saved OARW dev reports (data/oarw/sample) are not available")

SECRET = "SECRET-RATIONALE"


@pytest.fixture(scope="module")
def reports():
    return real_reports.load_reports(DB, limit=3)


def stub_planner_factory(settings, on_call):
    """Same groups under every condition; the rationale text exists unless the condition is `none`."""

    def plan(question, cards):
        first = lambda i, k=0: cards[i]["units"][k]["id"]
        rationale = "" if settings.group_plan_rationale == "none" else f"{SECRET}-{settings.group_plan_rationale}"
        draft = GroupPlanDraft(
            groups=[
                GroupPlanItemDraft(rationale=rationale, kind="common_approach", point="A shared point.", unit_ids=[first(0), first(1)]),
                GroupPlanItemDraft(rationale=rationale, kind="contrast", point="Another point.", unit_ids=[first(2), first(3), first(4)]),
            ]
        )
        prompt = _build_group_plan_prompt(question, cards, settings.writer_sentences_per_paper, settings.group_plan_rationale)
        on_call(prompt, json.dumps(draft.model_dump()), 0.01)
        return draft

    return plan


def stub_writer(prompt: str) -> str:
    plan = json.loads(prompt.split("Plan:\n", 1)[1])
    return json.dumps(
        [
            {
                "name": entry["name"],
                "sentences": [
                    {
                        "text": " and ".join(f"{p['title'][:25]} states a fact [{p['label']}]" for p in entry["papers"]) + ".",
                        "unit_ids": [u["id"] for p in entry["papers"] for u in p["units"]][:2],
                    }
                ],
            }
            for entry in plan
        ]
    )


def settings() -> Settings:
    return Settings(llm_api_key="test-key")


def test_run_order_covers_every_call_once_and_is_seeded(reports):
    order = ra.run_order(reports, 3, seed=1)
    keys = [ra.call_key(r.id, c, n) for r, c, n in order]
    assert len(keys) == len(set(keys)) == len(reports) * len(ra.CONDITIONS) * 3
    assert keys == [ra.call_key(r.id, c, n) for r, c, n in ra.run_order(reports, 3, seed=1)]
    assert keys != [ra.call_key(r.id, c, n) for r, c, n in ra.run_order(reports, 3, seed=2)]
    first_repeat = [c for r, c, n in order if r.id == reports[0].id and n == 1]
    assert sorted(first_repeat) == sorted(ra.CONDITIONS)  # all three conditions of a target and repeat sit together


def test_every_call_is_recorded_and_a_rerun_resumes(reports, tmp_path):
    path = tmp_path / "dev.jsonl"
    new = ra.run_phase(reports[:2], settings(), path, repeats=2, seed=1, planner_factory=stub_planner_factory, writer=stub_writer)
    assert len(new) == 2 * 3 * 2 and len(ra.read_records(path)) == len(new)
    assert all(r["error"] is None and r["groups"] and r["metrics"]["multi_paper_share"] is not None for r in new)
    assert all(0 <= r["metrics"]["bc"] <= 1 for r in new)
    shas = {(r["report_id"], r["condition"]): r["prompt_sha"] for r in new}
    for report in reports[:2]:  # the condition really changes the prompt the planner received
        assert len({shas[(report.id, c)] for c in ra.CONDITIONS}) == 3
    assert ra.run_phase(reports[:2], settings(), path, repeats=2, seed=1, planner_factory=stub_planner_factory, writer=stub_writer) == []
    assert len(ra.read_records(path)) == len(new)


def test_a_failed_call_is_an_outcome_not_an_exception(reports, tmp_path):
    def broken(settings_, on_call):
        def plan(question, cards):
            raise ValueError("the planner answered nothing usable")

        return plan

    path = tmp_path / "dev.jsonl"
    new = ra.run_phase(reports[:1], settings(), path, repeats=1, seed=1, planner_factory=broken, writer=stub_writer)
    assert len(new) == 3 and all("planner answered nothing usable" in r["error"] for r in new)
    result = ra.analyze_records(ra.read_records(path))
    assert result["metrics"]["failed"]["mean"] == {"before": 1.0, "none": 1.0, "after": 1.0}


def test_the_sheet_hides_the_condition_and_the_rationale(reports, tmp_path):
    records = ra.run_phase(reports, settings(), tmp_path / "dev.jsonl", repeats=1, seed=1, planner_factory=stub_planner_factory, writer=stub_writer)
    sheet, key = ra.make_sheet(records, seed=1, per_condition=4)
    assert (sheet, key) == ra.make_sheet(records, seed=1, per_condition=4)
    assert len(sheet) == len(key) == 12 and [row["row"] for row in sheet] == list(range(1, 13))
    assert set(sheet[0]) == {"row", "point", "kind", "members", "label", "note"}
    assert SECRET not in json.dumps(sheet)
    assert {k["condition"] for k in key} == set(ra.CONDITIONS)
    assert all(sum(k["condition"] == c for k in key) == 4 for c in ra.CONDITIONS)
    assert all(row["members"].count("::") >= 2 for row in sheet)  # every group shows its members' chosen units


def test_scoring_uses_the_key_and_refuses_unlabelled_rows(reports, tmp_path):
    records = ra.run_phase(reports, settings(), tmp_path / "dev.jsonl", repeats=1, seed=1, planner_factory=stub_planner_factory, writer=stub_writer)
    sheet, key = ra.make_sheet(records, seed=1, per_condition=6)
    with pytest.raises(ValueError):
        ra.score_sheet(sheet, key)
    condition_of = {int(k["row"]): k["condition"] for k in key}
    for row in sheet:  # a reader who finds every group of `none` unsupported and every other group valid
        row["label"] = "unsupported" if condition_of[row["row"]] == "none" else "valid"
    result = ra.score_sheet(sheet, key, seed=1, bootstraps=300)
    shares = {c: v["share"] for c, v in result["conditions"].items()}
    assert shares == {"before": 0.0, "none": 1.0, "after": 0.0}
    difference = result["differences"]["none_minus_before"]
    assert difference["difference"] == 1.0 and difference["ci95"][0] > 0
    assert result["differences"]["after_minus_before"]["difference"] == 0.0
    low, high = ra.clopper_pearson(0, 60)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 60))


def test_stability_and_the_paired_comparison(reports, tmp_path):
    records = ra.run_phase(reports, settings(), tmp_path / "dev.jsonl", repeats=2, seed=1, planner_factory=stub_planner_factory, writer=stub_writer)
    result = ra.analyze_records(records)
    assert result["targets"] == len(reports) and result["calls"] == len(records)
    stability = result["metrics"]["stability"]["mean"]
    assert stability == {"before": 1.0, "none": 1.0, "after": 1.0}  # the stub plans the same groups every time
    assert result["metrics"]["n_groups"]["mean"]["before"] == 2.0
    assert set(result["metrics"]["n_groups"]["p"]) == {"before_vs_none", "before_vs_after"}
    assert ra.jaccard(frozenset({1, 2}), frozenset({2, 3})) == pytest.approx(1 / 3) and ra.jaccard(frozenset(), frozenset()) == 1.0


def test_dry_run_counts_the_calls_and_never_calls_an_llm(reports):
    summary = ra.dry_run(reports, settings(), repeats=3)
    assert summary["targets"] == 3 and summary["calls_per_condition"] == 9
    chars = summary["planner_prompt_chars"]
    assert chars["none"] < chars["before"] <= chars["after"]  # `after` only moves the rationale, so it is as long as `before`
