"""Cost and time report (`scripts/run_cost.py`) and the measuring flags of the benchmark runner. Inputs are the real run logs of
`logs/pipeline_runs/` (skipped when none holds an LLM call) and the real settings of the app."""
import json
import re
from pathlib import Path

import pytest

import run_benchmark_pipeline as runner
from app.config import get_settings
from app.llm import llm_usage_mark, llm_usage_since
from scripts.run_cost import find_log, parse_log, render, summarise

LOG_DIR = Path("logs/pipeline_runs")
SUMMARY = re.compile(r"LLM usage\*\*: (\d+) calls, (\d+) prompt tokens, (\d+) completion tokens, cost ([\d.]+) USD")


def _real_log() -> Path:
    for path in sorted(LOG_DIR.glob("run_*.md"), reverse=True)[:400]:
        text = path.read_text(encoding="utf-8")
        agents = parse_log(text)
        if sum(v["calls"] > 0 for v in agents.values()) >= 2 and "## Pipeline Summary" in text:
            return path
    pytest.skip("no run log with an LLM call in logs/pipeline_runs")


def test_without_caches_switches_off_every_answer_cache() -> None:
    settings = get_settings()
    off = runner.without_caches(settings)
    assert all(getattr(off, field) is None for field in runner.CACHE_PATH_FIELDS)
    assert all(field in type(settings).model_fields for field in runner.CACHE_PATH_FIELDS)
    assert settings.edge_plan_cache_path is not None  # the original settings are not changed


def test_a_usage_row_is_one_json_line_with_the_usage_of_the_question(tmp_path) -> None:
    out = tmp_path / "usage.jsonl"
    usage = llm_usage_since(llm_usage_mark())  # real counter; no call was made since the mark
    runner.append_usage_row(str(out), "vera", "Q01", "abc", 12.345, usage)
    runner.append_usage_row(str(out), "vera", "Q02", "def", 1.0, usage)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["Q01", "Q02"] and rows[0]["seconds"] == 12.35
    assert {"calls", "prompt_tokens", "completion_tokens", "cost", "arm", "report_id"} <= set(rows[0])


def test_a_real_run_log_is_split_by_agent_and_the_agents_add_up_to_the_pipeline_total() -> None:
    path = _real_log()
    text = path.read_text(encoding="utf-8")
    agents = parse_log(text)
    assert "WriterAgent" in agents and all(v["seconds"] >= 0 for v in agents.values())
    total_calls, total_prompt, _, total_cost = (float(x) for x in SUMMARY.findall(text)[-1])
    # The agents of a run with no call outside them add up to the pipeline total; the summary block is not read as an agent.
    assert sum(v["calls"] for v in agents.values()) == total_calls
    assert sum(v["prompt_tokens"] for v in agents.values()) == total_prompt
    assert abs(sum(v["cost"] for v in agents.values()) - total_cost) < 1e-3
    assert max(v["calls"] for v in agents.values()) < total_calls  # no agent carries the whole run


def test_summary_finds_the_log_of_a_report_and_averages_per_target(tmp_path) -> None:
    path = _real_log()
    report_id = next(line for line in path.read_text(encoding="utf-8").splitlines() if "**Report ID**" in line).split("`")[1]
    assert find_log(LOG_DIR, report_id) == path
    calls, prompt, completion, cost = (float(x) for x in SUMMARY.findall(path.read_text(encoding="utf-8"))[-1])
    row = {"arm": "x", "id": "Q01", "report_id": report_id, "seconds": 10.0, "calls": calls, "prompt_tokens": prompt, "completion_tokens": completion, "cost": cost}
    summary = summarise([row, {**row, "seconds": 20.0, "report_id": "no-such-report"}], LOG_DIR)
    assert summary["targets"] == 2 and summary["total"]["seconds"] == 15.0 and summary["logs_found"] >= 1
    assert "WriterAgent" in summary["agents"] and "total" in render("x", summary)
