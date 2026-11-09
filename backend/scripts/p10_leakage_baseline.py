"""P10 leakage baseline: paragraph purity of the flat writer against the outline (design §5.2, OQ-09).

The flat writer has no sections, so leakage is approximated: every paragraph of the draft is given the section that
holds most of its cited papers (a paper counts for every section it belongs to), and a citation whose paper is not a
member of that section counts as deviating; papers in no section are skipped. Purity = 1 - deviating citations / citations. This is an approximation of the sectioned writer's leakage
rate, not the same quantity.

For each saved report (it needs `units` and an `outline`, so a report from the LLM extraction backend) the script
re-runs the flat WriterAgent on the report's units (one LLM call) and prints the purity of both that draft and the
report's own markdown (the sectioned draft when the report came from it).

    cd backend && python scripts/p10_leakage_baseline.py <report_id> [<report_id> ...]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import Outline, ResearchReport  # noqa: E402

_LABEL = re.compile(r"\[R(\d+)\]")


def paragraph_purity(markdown: str, outline: Outline, label_to_paper_id: dict[str, str]) -> dict:
    """Citation counts per paragraph of `markdown` (References and headings skipped) against the outline sections."""

    homes: dict[str, set[str]] = {}
    for section in outline.sections:
        for paper_id in section.paper_ids:
            homes.setdefault(paper_id, set()).add(section.name)
    order = {section.name: index for index, section in enumerate(outline.sections)}
    body = markdown.split("## References", 1)[0]
    citations = deviating = paragraphs = 0
    for block in re.split(r"\n\s*\n", body):
        text = "\n".join(line for line in block.splitlines() if not line.lstrip().startswith("#")).strip()
        cited = [paper_id for paper_id in (label_to_paper_id.get(f"R{n}") for n in _LABEL.findall(text)) if paper_id in homes]
        if not cited:
            continue
        paragraphs += 1
        counts = Counter(name for paper_id in cited for name in homes[paper_id])
        top = min(counts, key=lambda name: (-counts[name], order.get(name, len(order))))
        citations += len(cited)
        deviating += sum(top not in homes[paper_id] for paper_id in cited)
    return {
        "paragraphs": paragraphs,
        "citations": citations,
        "deviating_citations": deviating,
        "purity": 1 - deviating / citations if citations else None,
    }


def _flat_draft(report: ResearchReport) -> str:
    from app.config import get_settings
    from app.llm import dspy_context
    from app.services.pipeline import WriterAgent, units_to_claims

    with dspy_context(get_settings()):
        draft = WriterAgent()(
            question=report.question,
            claims=units_to_claims(report.units),
            open_gaps=report.synthesis.open_gaps,
            papers=report.papers,
        )
    return draft.markdown


def main() -> None:
    from app.config import get_settings
    from app.store import SQLiteReportStore

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report_ids", nargs="+")
    args = parser.parse_args()
    store = SQLiteReportStore(get_settings().report_db_path)
    for report_id in args.report_ids:
        report = store.get(report_id)
        if report is None or report.outline is None or not report.units:
            print(f"{report_id}: skipped (report missing, or no outline, or no units)")
            continue
        labels = {ref.label: ref.paper_id for ref in report.references}
        flat = paragraph_purity(_flat_draft(report), report.outline, labels)
        stored = paragraph_purity(report.related_work_markdown, report.outline, labels)
        print(f"{report_id}: flat writer {flat} | stored draft {stored}")


if __name__ == "__main__":
    main()
