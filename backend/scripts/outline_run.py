"""Run the paragraph outline step (P6, DEC-ARCH-32) alone on the saved extraction of a benchmark phase.

Each saved report of the extraction database supplies the question, the papers and the sentence units; the script
builds the outline from them with the cache off and keeps, per report, the outline cards, the outline and the raw LLM
answer under `data/oarw/p6/<db folder>/`. It prints one row per report and a summary: paragraphs, papers left out of
every paragraph in the first answer, papers in more than one paragraph, papers judged from the title alone, answers
needed and failed reports (a report fails when papers are still left out after every ask). No threshold
is applied; the numbers are for the author to read.

    python scripts/outline_run.py dry-run [--db data/oarw/test/vera-core.db] [--limit N]
    python scripts/outline_run.py --confirm-paid run [--db ...] [--limit N]     # paid: one LLM call per report
    python scripts/outline_run.py summarize [--db ...]                          # numbers of the saved outlines, no LLM call

`dry-run` builds the outline input of every report (no LLM call) and prints the size of the prompt. The database is the
saved extraction of a benchmark phase; an outline of the older format in it is read as no outline and never used.
Run from `backend/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import mean

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))

from app.config import Settings  # noqa: E402
from app.services.outline import _build_prompt, build_outline, build_paper_cards  # noqa: E402
from rationale_ablation import load_reports  # noqa: E402

DB = "data/oarw/test/vera-core.db"
OUT_DIR = "data/oarw/p6"


def input_summary(report) -> dict:
    cards = build_paper_cards(report.papers, report.units)
    return {
        "papers": len(report.papers),
        "title_only": sum(not card["sentences"] for card in cards),
        "max_paragraphs": len(report.papers) // 2,
        "prompt_chars": len(_build_prompt(report.question, cards, len(report.papers) // 2)),
    }


async def run_one(report, settings: Settings) -> dict:
    cards = build_paper_cards(report.papers, report.units)
    record: dict = {"report_id": report.id, "question": report.question, "cards": cards, "error": None}
    try:
        outline = await build_outline(
            report.question, report.papers, report.units, settings.model_copy(update={"outline_cache_path": None})
        )
        record["outline"] = outline.model_dump()
    except Exception as exc:  # a failed report is an outcome of the step: recorded and counted, never hidden
        record["error"] = f"{type(exc).__name__}: {exc}"[:500]
        record["raw_answers"] = getattr(exc, "raw_answers", [])
    return record


def row(record: dict, papers: int) -> dict:
    if record["error"]:
        return {"report": record["report_id"][:8], "error": record["error"][:120]}
    diagnostics = record["outline"]["diagnostics"]
    sizes = diagnostics["papers_per_section"]
    has_background = record["outline"]["sections"][0]["name"] == "Background"
    body_sizes = sizes[1:] if has_background else sizes  # the Background is a fixed paragraph, not a body paragraph
    return {
        "report": record["report_id"][:8],
        "papers": papers,
        "paragraphs": diagnostics["sections_final"],
        "background_size": sizes[0] if has_background else 0,
        "background_only": len(diagnostics.get("background_only_papers", [])),
        "largest_body_share": round(max(body_sizes or [0]) / papers, 3),
        "largest_share": round(max(sizes) / papers, 3),
        "single_paper_paragraphs": sum(size == 1 for size in diagnostics["papers_per_section"]),
        "dissolved": len(diagnostics["sections_removed"]),
        "first_answer_missing": diagnostics["first_answer_missing_count"],
        "multi_membership_rate": diagnostics["multi_membership_rate"],
        "title_only": len(diagnostics["title_only_papers"]),
        "attempts": diagnostics["attempts"],
        "repairs": len(record["outline"]["warnings"]),
    }


def summarize(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r]
    return {
        "reports": len(rows),
        "failed": len(rows) - len(done),
        "mean_paragraphs": round(mean(r["paragraphs"] for r in done), 2) if done else None,
        "mean_largest_share": round(mean(r["largest_share"] for r in done), 3) if done else None,
        "mean_largest_body_share": round(mean(r["largest_body_share"] for r in done), 3) if done else None,
        "mean_background_size": round(mean(r["background_size"] for r in done), 2) if done else None,
        "max_background_size": max((r["background_size"] for r in done), default=None),
        "background_only_papers": sum(r["background_only"] for r in done),
        "single_paper_paragraphs": sum(r["single_paper_paragraphs"] for r in done),
        "dissolved_paragraphs": sum(r["dissolved"] for r in done),
        "mean_first_answer_missing_share": round(mean(r["first_answer_missing"] / r["papers"] for r in done), 3) if done else None,
        "mean_multi_membership_rate": round(mean(r["multi_membership_rate"] for r in done), 3) if done else None,
        "reports_needing_more_than_one_answer": sum(r["attempts"] > 1 for r in done),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dry-run", "run", "summarize"])
    parser.add_argument("--db", default=DB)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--confirm-paid", action="store_true")
    args = parser.parse_args()

    if args.command == "summarize":  # no LLM call: the numbers of the outlines saved by an earlier run
        out_dir = BACKEND / OUT_DIR / Path(args.db).parent.name
        rows = []
        for path in sorted(out_dir.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            papers = record["outline"]["diagnostics"]["paper_count"] if not record["error"] else 0
            rows.append(row(record, papers))
            print(rows[-1])
        print(json.dumps(summarize(rows), indent=2))
        return

    reports = load_reports(args.db, limit=args.limit)
    if args.command == "dry-run":
        rows = [{"report": report.id[:8], **input_summary(report)} for report in reports]
        print(json.dumps({"reports": len(reports), "llm_calls_min": len(reports), "inputs": rows}, indent=2))
        return
    if not args.confirm_paid:
        raise SystemExit("`run` calls the paid LLM API: pass --confirm-paid once the author has approved the run.")

    settings = Settings()
    out_dir = BACKEND / OUT_DIR / Path(args.db).parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for report in reports:
        record = asyncio.run(run_one(report, settings))
        (out_dir / f"{report.id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(row(record, len(report.papers)))
        print(rows[-1])
    print(json.dumps(summarize(rows), indent=2))
    print("written", out_dir)


if __name__ == "__main__":
    main()
