"""Run the smoothing and direct-answer steps (DEC-ARCH-37) on saved reports and print them next to their source sentences, for
reading by hand. Calls the model (paid) unless the answers are in the frame cache; writes the results to a JSON file and
never changes the database it reads. With `--save-db` it also writes the reports, with the smoothed texts and the direct
answer in their presentation layer, to a new database, so that the interface can show them.

    PYTHONPATH=. python scripts/presentation_models.py --db data/oarw/test_50/vera-q-pilot5.db --out <file>.json
    PYTHONPATH=. python scripts/presentation_models.py --db <db> --match-db <db of the targets> --context title|abstract --out <file>.json
    PYTHONPATH=. python scripts/presentation_models.py --db <vera-q db> --n 5 --out <file>.json --save-db <new db>
"""
from __future__ import annotations

import argparse
import json
import sqlite3

from app.config import get_settings
from app.models import ResearchReport
from app.services.frame_steps import direct_answer, smooth_presentation
from app.services.query_frame import build_presentation
from app.store import SQLiteReportStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--context", choices=("title", "abstract"), default="title", help="what the smoothing prompt shows of each paper besides its sentences")
    parser.add_argument("--match-db", help="take the questions of the first n reports of this database and read the reports of --db with those questions, in that order")
    parser.add_argument("--skip-direct", action="store_true", help="smoothing only: no direct-answer call")
    parser.add_argument("--save-db", help="also save the reports with their smoothed texts and direct answer to this new database")
    args = parser.parse_args()

    def load(path: str) -> list[ResearchReport]:
        connection = sqlite3.connect(path)
        try:
            return [ResearchReport.model_validate(json.loads(p)) for (p,) in connection.execute("SELECT payload FROM reports")]
        finally:
            connection.close()

    reports = load(args.db)[: args.n]
    if args.match_db:
        by_question = {report.question: report for report in load(args.db)}
        reports = [by_question[report.question] for report in load(args.match_db)[: args.n]]
    settings = get_settings()
    results = []
    store = SQLiteReportStore(args.save_db) if args.save_db else None
    for report in reports:
        log: list[dict] = []
        smoothed = smooth_presentation(report, settings, settings.frame_cache_path, log, args.context)
        answer = None if args.skip_direct else direct_answer(report, settings, settings.frame_cache_path, log, smoothed)
        if store is not None:
            report.presentation = report.presentation or build_presentation(report)
            report.presentation.smoothed = smoothed
            report.presentation.direct_answer = answer
            store.save(report)
        results.append({"question": report.question, "direct_answer": answer.model_dump() if answer else None, "smoothed": [row.model_dump() for row in smoothed], "calls": len(log)})
        print("=" * 100)
        print(report.question[:160].replace("\n", " "))
        if answer:
            print(f"\n## Direct answer\n{answer.summary}")
        for row in smoothed:
            print(f"\n- {row.lead}\n  TEXT: {row.text}")
            for ev in row.evidence:
                print(f"    [{ev.label}] {ev.text}")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=1)
    print(f"\nreports in: {len(reports)}, results out: {len(results)}")


if __name__ == "__main__":
    main()
