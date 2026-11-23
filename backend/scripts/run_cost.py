"""Cost and time per target of the arms (0 LLM calls; reads the files a measuring run wrote).

Input: one usage file per arm written by `run_benchmark_pipeline.py --usage-out` (one JSON row per answered question) and, for the
split by step, the run logs of `logs/pipeline_runs/` (they carry the seconds and the LLM usage of every agent; a log is found by the
report id of the row). Output: per arm the mean per target of seconds, LLM calls, prompt and completion tokens and cost, and the
same per agent when the logs are there.

A number measured with the answer caches on is not a cost: a cached step reports 0 calls. Measure with `--no-cache`
(`CACHE_PATH_FIELDS` in `run_benchmark_pipeline.py`); this script prints a warning for a step that made no call in every row.

Run: PYTHONPATH=. python scripts/run_cost.py --usage vera=cost-vera.jsonl --usage vera-noedges=cost-noedges.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# Step names of runs made before the rename (DEC-ARCH-41): the logs on disk keep them, the summary uses the current ones.
LEGACY_NAMES = {"SearchAgent": "Search", "UnitAgent": "Segment", "FrameAgent": "Frame", "OutlineAgent": "Cluster", "EdgeAgent": "Relate", "WriterAgent": "Write"}
AGENT = re.compile(r"^## \[(\d+)/(\d+)\] (\w+)$")
DURATION = re.compile(r"^- \*\*Duration\*\*: ([\d.]+)s$")
USAGE = re.compile(r"^- \*\*LLM usage\*\*: (\d+) calls, (\d+) prompt tokens, (\d+) completion tokens, cost ([\d.]+) USD$")


def read_usage(path: str) -> list[dict]:
    """The rows of a usage file."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_log(text: str) -> dict[str, dict[str, float]]:
    """Per agent of one run log: seconds, calls, prompt and completion tokens, cost."""
    agents: dict[str, dict[str, float]] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("## ") and not AGENT.match(line):  # "## Pipeline Summary": its totals are not an agent's
            current = None
            continue
        match = AGENT.match(line)
        if match:
            current = LEGACY_NAMES.get(match.group(3), match.group(3))
            agents[current] = {"seconds": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
            continue
        if current is None:
            continue
        match = DURATION.match(line)
        if match:
            agents[current]["seconds"] = float(match.group(1))
            continue
        match = USAGE.match(line)
        if match:
            agents[current].update(calls=int(match.group(1)), prompt_tokens=int(match.group(2)), completion_tokens=int(match.group(3)), cost=float(match.group(4)))
    return agents


def find_log(log_dir: Path, report_id: str) -> Path | None:
    """The run log of a report: `run_<time>_<first 8 characters of the id>.md` with the full id in its header."""
    for path in sorted(log_dir.glob(f"run_*_{report_id[:8]}.md")):
        with open(path, encoding="utf-8") as handle:
            if any(report_id in line for _, line in zip(range(12), handle)):
                return path
    return None


def summarise(rows: list[dict], log_dir: Path) -> dict:
    """Mean per target, overall and per agent."""
    n = len(rows)
    keys = ("seconds", "calls", "prompt_tokens", "completion_tokens", "cost")
    total = {key: sum(float(row.get(key, 0)) for row in rows) / n for key in keys}
    per_agent: dict[str, dict[str, float]] = defaultdict(lambda: {key: 0.0 for key in keys})
    seen = defaultdict(int)
    for row in rows:
        path = find_log(log_dir, row["report_id"])
        if path is None:
            continue
        for name, values in parse_log(path.read_text(encoding="utf-8")).items():
            seen[name] += 1
            for key in keys:
                per_agent[name][key] += values[key]
    agents = {name: {key: value / seen[name] for key, value in values.items()} for name, values in per_agent.items()}
    return {"targets": n, "logs_found": max(seen.values(), default=0), "total": total, "agents": agents}


def render(name: str, summary: dict) -> str:
    """Text table of one arm."""
    out = [f"== {name}: {summary['targets']} targets, run logs found for {summary['logs_found']}"]
    out.append(f"{'':<14}{'seconds':>9}{'calls':>7}{'prompt':>10}{'completion':>12}{'cost USD':>10}")
    rows = [("total", summary["total"])] + list(summary["agents"].items())
    for label, v in rows:
        out.append(f"{label:<14}{v['seconds']:>9.1f}{v['calls']:>7.1f}{v['prompt_tokens']:>10.0f}{v['completion_tokens']:>12.0f}{v['cost']:>10.4f}")
    silent = [label for label, v in summary["agents"].items() if v["calls"] == 0 and label not in ("Search", "Segment")]
    if silent:
        out.append(f"note: no LLM call in any row for {', '.join(silent)} (a cached step, or a step without a model)")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usage", action="append", required=True, help="arm=path of a usage file (repeat)")
    parser.add_argument("--log-dir", default="logs/pipeline_runs")
    parser.add_argument("--json", default=None, help="also write the summaries to this file")
    args = parser.parse_args()
    result = {}
    for item in args.usage:
        name, _, path = item.partition("=")
        result[name] = summarise(read_usage(path), Path(args.log_dir))
        print(render(name, result[name]) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
