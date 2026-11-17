"""Print the presentation layer (DEC-ARCH-37) that code builds from saved reports, 0 LLM calls, for reading by hand.

    PYTHONPATH=. python scripts/show_presentation.py --db data/oarw/test_50/vera-v9-r2.db --n 5
"""
from __future__ import annotations

import argparse
import json
import sqlite3

from app.models import ResearchReport
from app.services.query_frame import build_presentation, presentation_faults

PARTS = (("Understood", "understood"), ("Coverage", "coverage"), ("Approaches", "approaches"), ("Common points", "common"), ("Trade-offs", "tradeoffs"), ("Section questions", "section_questions"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", required=True)
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()
    connection = sqlite3.connect(args.db)
    try:
        rows = [ResearchReport.model_validate(json.loads(p)) for (p,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()
    for report in rows[: args.n]:
        presentation = build_presentation(report)
        print("=" * 100)
        print(report.question[:160].replace("\n", " "))
        for title, name in PARTS:
            items = getattr(presentation, name)
            if not items:
                continue
            print(f"\n## {title}")
            for item in items:
                print(f"- {item.lead}")
                for ev in item.evidence:
                    print(f"    [{ev.label}] {ev.text}")
                for number, branch in enumerate(item.branches, 1):
                    print(f"    branch {number}")
                    for ev in branch:
                        print(f"      [{ev.label}] {ev.text}")
        print(f"\nfaults: {presentation_faults(report, presentation) or 'none'}")


if __name__ == "__main__":
    main()
