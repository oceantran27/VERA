"""Run the smoothing and direct-answer steps (DEC-ARCH-37) on saved reports and print them next to their source sentences, for
reading by hand. Calls the model (paid) unless the answers are in the frame cache; writes the results to a JSON file and
never changes the database.

    PYTHONPATH=. python scripts/presentation_models.py --db data/oarw/test_50/vera-q-pilot5.db --out <file>.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3

from app.config import get_settings
from app.models import ResearchReport
from app.services.frame_steps import direct_answer, smooth_presentation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()
    connection = sqlite3.connect(args.db)
    try:
        reports = [ResearchReport.model_validate(json.loads(p)) for (p,) in connection.execute("SELECT payload FROM reports")][: args.n]
    finally:
        connection.close()
    settings = get_settings()
    results = []
    for report in reports:
        log: list[dict] = []
        smoothed = smooth_presentation(report, settings, settings.frame_cache_path, log)
        answer = direct_answer(report, settings, settings.frame_cache_path, log)
        results.append({"question": report.question, "direct_answer": answer.model_dump(), "smoothed": [row.model_dump() for row in smoothed], "calls": len(log)})
        print("=" * 100)
        print(report.question[:160].replace("\n", " "))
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
