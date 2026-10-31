#!/usr/bin/env python3
"""Benchmark Suite Runner: scores the saved reports of one arm (deterministic Tier 1 structure
and multi-source synthesis metrics) and writes `results_<arm>.json`, the input of
`app.evaluation.eval_compare` (DEC-EVAL-18).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import Settings, get_settings
from app.evaluation.integrity_checker import evaluate_full_report, evaluate_structural_integrity
from app.models import ResearchReport
from app.store import SQLiteReportStore


def calculate_metrics_group(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate mean metric scores for a group of evaluated reports."""
    n = len(reports)
    if n == 0:
        return {
            "sample_count": 0,
            "mean_vcr": 0.0,
            "mean_bc": 0.0,
            "mean_pcr": 0.0,
            "rsp_parity_rate": 0.0,
            "mean_multi_paper_share": 0.0,
            "mean_citation_density": 0.0,
            "mean_words": 0.0,
            "mean_cited_sentences": 0.0,
        }

    mean_vcr = sum(r["vcr"] for r in reports) / n
    mean_bc = sum(r["bc"] for r in reports) / n
    mean_pcr = sum(r["pcr"] for r in reports) / n
    mean_rsp = sum(1 for r in reports if r["rsp"]) / n
    mean_mps = sum(r.get("multi_paper_share", 0.0) or 0.0 for r in reports) / n
    mean_cd = sum(r.get("citation_density", 0.0) or 0.0 for r in reports) / n
    mean_words = sum(r.get("words", 0.0) or 0.0 for r in reports) / n
    mean_cs = sum(r.get("cited_sentences", 0.0) or 0.0 for r in reports) / n

    return {
        "sample_count": n,
        "mean_vcr": round(mean_vcr, 4),
        "mean_bc": round(mean_bc, 4),
        "mean_pcr": round(mean_pcr, 4),
        "rsp_parity_rate": round(mean_rsp, 4),
        "mean_multi_paper_share": round(mean_mps, 4),
        "mean_citation_density": round(mean_cd, 4),
        "mean_words": round(mean_words, 2),
        "mean_cited_sentences": round(mean_cs, 2),
    }


def save_detailed_evaluation_log(
    detailed_eval_records: list[dict[str, Any]],
    overall_metrics: dict[str, Any],
    domain_breakdown: dict[str, dict[str, Any]],
    log_dir: str = "logs/evaluations",
) -> Path:
    """Save full structural and synthesis evaluation trace to JSON."""
    dir_path = Path(log_dir)
    dir_path.mkdir(parents=True, exist_ok=True)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_file = dir_path / f"eval_details_{timestamp_str}.json"

    payload = {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(detailed_eval_records),
        "overall_metrics": overall_metrics,
        "domain_breakdown": domain_breakdown,
        "questions": detailed_eval_records,
    }

    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return log_file


async def run_benchmark(
    db_path: str,
    output_file: str,
    questions_file: str = "app/evaluation/data/benchmark_questions.json",
    limit: Optional[int] = None,
    log_dir: str = "logs/evaluations",
    arm: str = "arm",
    repeats: int = 1,
) -> dict[str, Any]:
    """Evaluate benchmark reports of one arm against deterministic structural and synthesis criteria."""
    q_path = Path(questions_file)
    if not q_path.exists():
        print(f"[ERROR] Benchmark questions file not found at: {q_path.resolve()}")
        return {}

    with open(q_path, "r", encoding="utf-8") as f:
        questions: list[dict[str, str]] = json.load(f)

    if limit is not None:
        questions = questions[:limit]

    store = SQLiteReportStore(db_path)
    all_reports = store.list_reports(limit=500)
    if not all_reports:
        print(f"[WARN] No reports found in SQLite database at {db_path}.")
        print("Run 'python run_benchmark_pipeline.py' first to generate benchmark reports.")
        return {}

    # Fetch full report objects from DB matching benchmark questions
    matched_pairs: list[tuple[dict[str, str], ResearchReport]] = []
    for q_item in questions:
        target_q = q_item["question"].strip().lower()
        matched_report: Optional[ResearchReport] = None

        for summary in all_reports:
            if summary.question.strip().lower() == target_q:
                matched_report = store.get(summary.id)
                if matched_report:
                    break

        if matched_report:
            matched_pairs.append((q_item, matched_report))
        else:
            print(f"[WARN] No saved report found for {q_item.get('id', 'Q')}: \"{q_item['question'][:60]}...\"")

    if not matched_pairs:
        print("[ERROR] None of the benchmark questions have matching reports in database.")
        print("Run 'python run_benchmark_pipeline.py' to generate baseline reports.")
        return {}

    print("=" * 75)
    print(f"        VERA CITATION EVALUATION BENCHMARK SUITE  [{arm}]")
    print("=" * 75)
    print(f"Matched reports:     {len(matched_pairs)} / {len(questions)}")
    print(f"Database source:     {db_path}")
    print(f"Output target:       {output_file}")
    print(f"Evaluation mode:     Deterministic Structural & Multi-Source Synthesis")
    print("=" * 75)

    reports_evaluated: list[dict[str, Any]] = []
    detailed_eval_records: list[dict[str, Any]] = []

    for idx, (q_item, report) in enumerate(matched_pairs, start=1):
        q_id = q_item.get("id", f"Q{idx:02d}")
        domain = q_item.get("domain", "general")
        topic = q_item.get("topic", "")

        print(f"\n[{idx:02d}/{len(matched_pairs)}] Evaluating {q_id} [{domain.upper()}] - {topic}")
        print(f"  Report ID: {report.id}")

        full_eval = evaluate_full_report(report)
        scores = full_eval.structural_scores
        extra = full_eval.synthesis_metrics

        vcr = scores.valid_citation_ratio
        bc = scores.bibliography_coverage
        pcr = scores.phantom_citation_rate
        rsp = scores.reference_section_parity
        mps = extra.get("multi_paper_share", 0.0) or 0.0
        cd = extra.get("citation_density", 0.0) or 0.0

        print(f"  -> Scores: VCR={vcr*100:.1f}% | BC={bc*100:.1f}% | RSP={'TRUE' if rsp else 'FALSE'} | Multi-Paper Share={mps*100:.1f}% | Citation Density={cd:.2f}")

        reports_evaluated.append({
            "question_id": q_id,
            "domain": domain,
            "topic": topic,
            "report_id": full_eval.report_id,
            "question": full_eval.question,
            "vcr": vcr,
            "bc": bc,
            "pcr": pcr,
            "rsp": rsp,
            **extra,
        })

        uncited_labels = scores.parity_details.get("uncited_body_labels", [])
        uncited_papers: list[dict[str, Any]] = []
        for u_label in uncited_labels:
            ref_entry = next((r for r in report.references if r.label == u_label), None)
            if ref_entry:
                matching_paper = next(
                    (p for p in report.papers if p.id == ref_entry.paper_id or p.title.strip().lower() == ref_entry.title.strip().lower()),
                    None,
                )
                uncited_papers.append({
                    "label": ref_entry.label,
                    "paper_id": ref_entry.paper_id,
                    "title": ref_entry.title,
                    "url": ref_entry.url,
                    "year": ref_entry.year,
                    "abstract": matching_paper.abstract if matching_paper else "",
                })

        detailed_eval_records.append({
            "question_id": q_id,
            "domain": domain,
            "topic": topic,
            "report_id": full_eval.report_id,
            "question": full_eval.question,
            "scores": {
                "vcr": vcr,
                "bc": bc,
                "pcr": pcr,
                "rsp": rsp,
                **extra,
            },
            "bc_analysis": {
                "cited_paper_count": scores.cited_paper_count,
                "available_paper_count": scores.available_paper_count,
                "cited_labels": scores.parity_details.get("cited_body_labels", []),
                "uncited_papers": uncited_papers,
            },
        })

    overall_metrics = calculate_metrics_group(reports_evaluated)

    domain_groups: dict[str, list[dict[str, Any]]] = {}
    for r in reports_evaluated:
        d = r["domain"]
        domain_groups.setdefault(d, []).append(r)

    domain_breakdown: dict[str, dict[str, Any]] = {}
    for d, group_reports in sorted(domain_groups.items()):
        domain_breakdown[d] = calculate_metrics_group(group_reports)

    summary = {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(reports_evaluated),
        "overall_metrics": overall_metrics,
        "domain_breakdown": domain_breakdown,
        "arm": arm,
        "scorecard": {
            "configuration": arm,
            "VCR": f"{overall_metrics['mean_vcr'] * 100:.1f}%",
            "BC": f"{overall_metrics['mean_bc'] * 100:.1f}%",
            "PCR": f"{overall_metrics['mean_pcr'] * 100:.1f}%",
            "RSP": f"{overall_metrics['rsp_parity_rate'] * 100:.1f}%",
            "Multi_Paper_Share": f"{overall_metrics['mean_multi_paper_share'] * 100:.1f}%",
            "Citation_Density": f"{overall_metrics['mean_citation_density']:.2f}",
        },
        "detailed_reports": reports_evaluated,
    }

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log_file_path = save_detailed_evaluation_log(
        detailed_eval_records=detailed_eval_records,
        overall_metrics=overall_metrics,
        domain_breakdown=domain_breakdown,
        log_dir=log_dir,
    )

    print("\n" + "=" * 75)
    print(f"      VERA BENCHMARK SUMMARY REPORT  [{arm}]")
    print("=" * 75)
    print(f"Total Evaluated Samples:     {len(reports_evaluated)}")
    print(f"Valid Citation Ratio (VCR):  {overall_metrics['mean_vcr'] * 100:.1f}%")
    print(f"Bibliography Coverage (BC):  {overall_metrics['mean_bc'] * 100:.1f}%")
    print(f"Phantom Citation Rate (PCR): {overall_metrics['mean_pcr'] * 100:.1f}%")
    print(f"Ref Section Parity (RSP):    {overall_metrics['rsp_parity_rate'] * 100:.1f}%")
    print(f"Multi-Paper Share:           {overall_metrics['mean_multi_paper_share'] * 100:.1f}%")
    print(f"Citation Density:            {overall_metrics['mean_citation_density']:.2f}")
    print(f"Mean Words:                  {overall_metrics['mean_words']:.1f}")
    print("-" * 75)
    print("DOMAIN-STRATIFIED BREAKDOWN:")
    for d, m in domain_breakdown.items():
        print(f"  • {d.upper():<14} ({m['sample_count']:02d} samples): Multi-Paper Share = {m['mean_multi_paper_share']*100:.1f}% | BC = {m['mean_bc']*100:.1f}%")
    print("=" * 75)
    print(f"Results saved to:      {out_path.resolve()}")
    print(f"Detailed trace log:    {log_file_path.resolve()}\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VERA Citation Evaluation Benchmark.")
    parser.add_argument(
        "--output",
        default=None,
        help="Đường dẫn lưu kết quả JSON (mặc định app/evaluation/data/results_<arm>.json).",
    )
    parser.add_argument(
        "--arm",
        default=None,
        help="Tên arm (mặc định lấy từ tên file db: bench_<arm>.db).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Số lần chạy đánh giá (giữ tương thích tham số; đánh giá cấu trúc là tất định).",
    )
    parser.add_argument(
        "--questions-file",
        default="app/evaluation/data/benchmark_questions.json",
        help="Đường dẫn file JSON chứa các câu hỏi benchmark.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Đường dẫn SQLite database (mặc định lấy từ Settings.report_db_path).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số câu hỏi cần benchmark (dùng để test tập nhỏ, ví dụ --limit 2).",
    )
    parser.add_argument(
        "--log-dir",
        default="logs/evaluations",
        help="Thư mục lưu file detailed evaluation trace log (mặc định là 'logs/evaluations').",
    )

    args = parser.parse_args()
    settings = get_settings()
    db_path = args.db_path or settings.report_db_path
    arm = args.arm or Path(db_path).stem.removeprefix("bench_")
    output = args.output or f"app/evaluation/data/results_{arm}.json"

    asyncio.run(
        run_benchmark(
            db_path=db_path,
            output_file=output,
            questions_file=args.questions_file,
            limit=args.limit,
            log_dir=args.log_dir,
            arm=arm,
            repeats=args.repeats,
        )
    )


if __name__ == "__main__":
    main()
