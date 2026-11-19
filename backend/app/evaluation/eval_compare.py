#!/usr/bin/env python3
"""Paired comparison of two benchmark arms (DEC-EVAL-18, design section 7).

    cd backend && python -m app.evaluation.eval_compare --a results_baseline-flat.json --b results_vera-core.json

`--a` is the baseline arm and `--b` the proposed arm; both files come from `python -m app.evaluation.eval_runner`.
Primary: multi_paper_share (multi-source synthesis rate) per question, paired Wilcoxon signed-rank, two-sided,
alpha 0.05, plus the BC guardrail. Secondary metrics are Holm-corrected. Results are paired by question id.
Negative results are printed the same way as positive ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from scipy.stats import wilcoxon

from app.evaluation.eval_models import ParsedMarkdownReport
from app.models import ResearchReport

ALPHA = 0.05
BC_GUARDRAIL = 0.05  # the proposed arm may lose at most 5 absolute points of bibliography coverage
PRIMARY = "multi_paper_share"
SECONDARY = ("vcr", "pcr", "citation_density", "words")
DESCRIPTIVE = ("bc", "leakage_rate", "cited_sentences")


def report_metrics(report: ResearchReport, parsed: ParsedMarkdownReport) -> dict[str, Optional[float]]:
    """Report-level secondary metrics that need no LLM call."""
    cited = [sentence for sentence in parsed.sentences if sentence.citation_labels]
    labels_per_sentence = [len(set(sentence.citation_labels)) for sentence in cited]
    body = report.related_work_markdown.split("## References", 1)[0]
    return {
        "cited_sentences": len(cited),
        "citation_density": sum(labels_per_sentence) / len(cited) if cited else 0.0,
        "multi_paper_share": sum(1 for n in labels_per_sentence if n >= 2) / len(cited) if cited else 0.0,
        "words": len(body.split()),
        "leakage_rate": report.writer_diagnostics.get("leakage_rate"),
    }


def load_results(path: str) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {record["question_id"]: record for record in data["detailed_reports"]}


def paired_values(a: dict[str, dict], b: dict[str, dict], metric: str) -> tuple[list[str], list[float], list[float]]:
    ids = [qid for qid in a if qid in b and a[qid].get(metric) is not None and b[qid].get(metric) is not None]
    return ids, [float(a[qid][metric]) for qid in ids], [float(b[qid][metric]) for qid in ids]


def paired_wilcoxon(a_values: list[float], b_values: list[float]) -> Optional[float]:
    """Two-sided p-value; None when there are no pairs, 1.0 when every difference is zero."""
    if not a_values:
        return None
    if all(x == y for x, y in zip(a_values, b_values)):
        return 1.0
    return float(wilcoxon(b_values, a_values, alternative="two-sided").pvalue)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[name] = running
    return adjusted


def _descriptive(a: dict[str, dict], b: dict[str, dict], metric: str) -> dict[str, Any]:
    """Mean of each arm over the questions it has a value for (leakage exists only for the sectioned arm)."""
    ids = [qid for qid in a if qid in b]
    a_values = [float(a[qid][metric]) for qid in ids if a[qid].get(metric) is not None]
    b_values = [float(b[qid][metric]) for qid in ids if b[qid].get(metric) is not None]
    mean_a = mean(a_values) if a_values else None
    mean_b = mean(b_values) if b_values else None
    delta = mean_b - mean_a if mean_a is not None and mean_b is not None else None
    return {"n": len(ids), "mean_a": mean_a, "mean_b": mean_b, "delta": delta}


def compare(a: dict[str, dict], b: dict[str, dict]) -> dict[str, Any]:
    """Paired comparison of two arms: for each metric the means and the paired tests over the questions both arms answered (DEC-EVAL-18)."""
    def row(metric: str) -> dict[str, Any]:
        ids, a_values, b_values = paired_values(a, b, metric)
        return {
            "n": len(ids),
            "mean_a": mean(a_values) if ids else None,
            "mean_b": mean(b_values) if ids else None,
            "delta": mean(b_values) - mean(a_values) if ids else None,
            "p": paired_wilcoxon(a_values, b_values),
        }

    primary = row(PRIMARY)
    secondary = {metric: row(metric) for metric in SECONDARY}
    adjusted = holm({m: r["p"] for m, r in secondary.items() if r["p"] is not None})
    for metric, value in adjusted.items():
        secondary[metric]["p_holm"] = value
    descriptive = {metric: _descriptive(a, b, metric) for metric in DESCRIPTIVE}
    bc_delta = descriptive["bc"]["delta"]
    return {
        "unmatched_a": sorted(set(a) - set(b)),
        "unmatched_b": sorted(set(b) - set(a)),
        "primary": primary,
        "primary_significant": primary["p"] is not None and primary["p"] < ALPHA,
        "guardrail_ok": bc_delta is not None and bc_delta >= -BC_GUARDRAIL,
        "secondary": secondary,
        "descriptive": descriptive,
    }


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_comparison(result: dict[str, Any], name_a: str, name_b: str) -> str:
    primary = result["primary"]
    verdict = "significant" if result["primary_significant"] else "not significant"
    direction = "" if primary["delta"] is None else (" (proposed arm higher)" if primary["delta"] > 0 else " (proposed arm not higher)")
    lines = [
        f"Arms: baseline = {name_a}, proposed = {name_b}; paired questions: {primary['n']}",
        f"Primary {PRIMARY}: {_fmt(primary['mean_a'])} -> {_fmt(primary['mean_b'])}, delta {_fmt(primary['delta'])}, "
        f"Wilcoxon p = {_fmt(primary['p'])} ({verdict} at alpha {ALPHA}){direction}",
        f"Guardrail (BC drop <= {BC_GUARDRAIL * 100:.0f} points): {'OK' if result['guardrail_ok'] else 'VIOLATED'}",
        "Secondary (Holm-adjusted p):",
    ]
    for metric, r in result["secondary"].items():
        lines.append(f"  {metric:<18} {_fmt(r['mean_a'])} -> {_fmt(r['mean_b'])}  delta {_fmt(r['delta'])}  p_holm {_fmt(r.get('p_holm'))}")
    lines.append("Descriptive (no test):")
    for metric, r in result["descriptive"].items():
        lines.append(f"  {metric:<18} {_fmt(r['mean_a'])} -> {_fmt(r['mean_b'])}  delta {_fmt(r['delta'])}  (n={r['n']})")
    if result["unmatched_a"] or result["unmatched_b"]:
        lines.append(f"Unmatched questions excluded: only in {name_a}: {result['unmatched_a']}; only in {name_b}: {result['unmatched_b']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="results JSON of the baseline arm")
    parser.add_argument("--b", required=True, help="results JSON of the proposed arm")
    args = parser.parse_args()
    result = compare(load_results(args.a), load_results(args.b))
    print(format_comparison(result, Path(args.a).stem, Path(args.b).stem))


if __name__ == "__main__":
    main()
