"""Rebuild the outline of saved reports with the fixed answer parser and compare it with the saved outline (plan.md OQ-25).

Before the fix, an analysis with brackets ahead of the JSON could turn an assignment into "General context" without a
warning, and the raw answers were not kept. This script re-asks the planner and the assigner of the saved papers (cache
off) and reports how the sections and the assignments differ. Differences are not all parsing: the model is not exactly
repeatable at temperature 0, so the planner may also give other sections; the raw answers (kept in
`Outline.diagnostics["raw_answers"]`) show how many answers had brackets before the JSON.

    python scripts/outline_reparse_check.py dry-run [--limit N]
    python scripts/outline_reparse_check.py --confirm-paid run [--limit N]     # paid; writes data/oarw/outline_reparse/<db name>.json

Run from `backend/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))

from app.config import Settings  # noqa: E402
from app.models import GENERAL_CONTEXT_SECTION  # noqa: E402
from app.services.outline import build_outline  # noqa: E402
from rationale_ablation import load_reports  # noqa: E402

DB = "data/oarw/sample/vera-core.db"
OUT_DIR = "data/oarw/outline_reparse"


def brackets_before_json(raw: str) -> bool:
    """True when the answer holds a `[` or `{` before the start of the final JSON block (the case the old parser mishandled)."""
    end = max(raw.rfind("]"), raw.rfind("}"))
    if end == -1:
        return False
    marker = raw.rfind("JSON:")
    head = raw[:marker] if marker != -1 else raw[: raw.find("[") if raw.find("[") != -1 else 0]
    return "[" in head or "{" in head


def compare(saved, rebuilt) -> dict:
    old = {a.paper_id: a for a in saved.assignments}
    new = {a.paper_id: a for a in rebuilt.assignments}
    same_sections = [s.name for s in saved.sections] == [s.name for s in rebuilt.sections]
    changed = [pid for pid in old if pid in new and old[pid].primary_section != new[pid].primary_section]
    to_general = [pid for pid in changed if old[pid].primary_section != GENERAL_CONTEXT_SECTION and new[pid].primary_section == GENERAL_CONTEXT_SECTION]
    from_general = [pid for pid in changed if old[pid].primary_section == GENERAL_CONTEXT_SECTION and new[pid].primary_section != GENERAL_CONTEXT_SECTION]
    raws = rebuilt.diagnostics.get("raw_answers", [])
    return {
        "papers": len(old),
        "same_sections": same_sections,
        "primary_changed": len(changed),
        "to_general_context": len(to_general),
        "from_general_context": len(from_general),
        "general_context_rate": {"saved": saved.diagnostics.get("general_context_rate"), "rebuilt": rebuilt.diagnostics.get("general_context_rate")},
        "secondary_rate": {"saved": saved.diagnostics.get("secondary_rate"), "rebuilt": rebuilt.diagnostics.get("secondary_rate")},
        "raw_answers": len(raws),
        "answers_with_brackets_before_json": sum(brackets_before_json(r["raw"]) for r in raws),
        "assignment_failed_count": rebuilt.diagnostics.get("assignment_failed_count"),
    }


async def rebuild(report, settings: Settings):
    return await build_outline(report.question, report.papers, settings.model_copy(update={"outline_cache_path": None}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dry-run", "run"])
    parser.add_argument("--db", default=DB)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--confirm-paid", action="store_true")
    args = parser.parse_args()

    reports = [r for r in load_reports(str(BACKEND / args.db), limit=args.limit) if r.outline]
    if args.command == "dry-run":
        # per report: 1 planner call + 2 assignment passes over every paper (+ a third pass for papers whose first two passes disagree)
        low = sum(1 + 2 * len(r.papers) for r in reports)
        print(json.dumps({"reports": len(reports), "papers": sum(len(r.papers) for r in reports), "llm_calls_min": low}, indent=2))
        return
    if not args.confirm_paid:
        raise SystemExit("`run` calls the paid LLM API: pass --confirm-paid once the author has approved the run.")
    results = {}
    settings = Settings()
    for report in reports:
        rebuilt = asyncio.run(rebuild(report, settings))
        results[report.id] = compare(report.outline, rebuilt) | {"raw_answers_kept": rebuilt.diagnostics.get("raw_answers", [])}
        print(report.id[:8], {k: v for k, v in results[report.id].items() if k != "raw_answers_kept"})
    out = BACKEND / OUT_DIR / (Path(args.db).parent.name + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
