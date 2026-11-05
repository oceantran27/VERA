#!/usr/bin/env python3
"""Citation distribution of the human Related Work in one or more `human.db` files (`DEC-EVAL-21`, `H`).

Reuses the sentence rule of `report_metrics` (cited sentence = parsed sentence with at least one `[Rn]` label;
multi-cited = at least two distinct labels). Prints targets, cited sentences, the pooled share of multi-cited
sentences, the per-target share and the papers per multi-cited sentence.
Run from backend/:  python scripts/human_distribution.py data/oarw/sample/human.db data/oarw/test/human.db
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.ast_parser import parse_markdown_report
from app.store import SQLiteReportStore


def labels_per_cited_sentence(db_path: str) -> list[list[int]]:
    """One list per report: the number of distinct labels of each cited sentence."""
    store = SQLiteReportStore(db_path)
    result: list[list[int]] = []
    for summary in store.list_reports(limit=500):
        report = store.get(summary.id)
        if report is None:
            continue
        parsed = parse_markdown_report(report.related_work_markdown, report.references)
        result.append([len(set(s.citation_labels)) for s in parsed.sentences if s.citation_labels])
    return result


def percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(per_report: list[list[int]]) -> dict[str, float]:
    pooled = [n for counts in per_report for n in counts]
    multi = [n for n in pooled if n >= 2]
    shares = [sum(1 for n in c if n >= 2) / len(c) for c in per_report if c]
    return {
        "targets": len(per_report),
        "cited_sentences": len(pooled),
        "pooled_multi_share": len(multi) / len(pooled) if pooled else 0.0,
        "target_share_mean": statistics.mean(shares) if shares else 0.0,
        "target_share_min": min(shares) if shares else 0.0,
        "target_share_max": max(shares) if shares else 0.0,
        "papers_per_multi_median": statistics.median(multi) if multi else 0,
        "papers_per_multi_p90": percentile(multi, 0.9) if multi else 0,
        "papers_per_multi_max": max(multi) if multi else 0,
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for db_path in sys.argv[1:]:
        print(db_path)
        for key, value in summarize(labels_per_cited_sentence(db_path)).items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
