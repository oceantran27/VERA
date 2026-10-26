#!/usr/bin/env python3
"""Benchmark Suite Runner: scores the saved reports of one arm (Tier 1 structure, Tier 2 judge) and writes
`results_<arm>.json`, the input of `app.evaluation.eval_compare`. Each report is scored `--repeats` times (DEC-EVAL-04)."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import Settings, get_settings
from app.evaluation.context_validator import ContextValidatorEngine
from app.evaluation.eval_compare import report_metrics
from app.evaluation.exemplar_store import FixedExemplarStore
from app.evaluation.integrity_checker import evaluate_structural_integrity
from app.evaluation.semantic_checker import evaluate_full_report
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
            "mean_citation_precision": 0.0,
            "mean_citation_recall": 0.0,
        }

    mean_vcr = sum(r["vcr"] for r in reports) / n
    mean_bc = sum(r["bc"] for r in reports) / n
    mean_pcr = sum(r["pcr"] for r in reports) / n
    mean_rsp = sum(1 for r in reports if r["rsp"]) / n
    mean_cp = sum(r["cp"] for r in reports) / n
    mean_cr = sum(r["cr"] for r in reports) / n

    return {
        "sample_count": n,
        "mean_vcr": round(mean_vcr, 4),
        "mean_bc": round(mean_bc, 4),
        "mean_pcr": round(mean_pcr, 4),
        "rsp_parity_rate": round(mean_rsp, 4),
        "mean_citation_precision": round(mean_cp, 4),
        "mean_citation_recall": round(mean_cr, 4),
    }


def save_detailed_evaluation_log(
    detailed_eval_records: list[dict[str, Any]],
    overall_metrics: dict[str, Any],
    domain_breakdown: dict[str, dict[str, Any]],
    evaluator_model: str = "gemini/gemini-2.5-flash",
    log_dir: str = "logs/evaluations",
) -> Path:
    """Save full hierarchical sentence-level and paper-level evaluation trace to JSON."""
    dir_path = Path(log_dir)
    dir_path.mkdir(parents=True, exist_ok=True)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_file = dir_path / f"eval_details_{timestamp_str}.json"

    payload = {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluator_model": evaluator_model,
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
    repeats: int = 3,
) -> dict[str, Any]:
    """Evaluate the benchmark reports of one arm against Tier 1 and Tier 2 criteria; the judge runs `repeats` times."""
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

    # Map question text (normalized) to benchmark metadata
    bm_lookup = {q["question"].strip().lower(): q for q in questions}

    # Fetch full report objects from DB matching benchmark questions
    matched_pairs: list[tuple[dict[str, str], ResearchReport]] = []
    
    # We want to find a report for each benchmark question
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
    print(f"Evaluator LLM:       gemini/gemini-2.5-flash (VeriFact-CoT), {repeats} repeat(s)")
    print("AI judge not calibrated (DEC-EVAL-14): internal reference only.")
    print("=" * 75)

    print("\n[INFO] Loading Fixed Few-Shot Exemplar Store (CS-domain only)...")
    exemplar_store = FixedExemplarStore()
    exemplar_store.load_exemplars()
    validator = ContextValidatorEngine()

    reports_evaluated: list[dict[str, Any]] = []
    detailed_eval_records: list[dict[str, Any]] = []

    for idx, (q_item, report) in enumerate(matched_pairs, start=1):
        q_id = q_item.get("id", f"Q{idx:02d}")
        domain = q_item.get("domain", "general")
        topic = q_item.get("topic", "")

        print(f"\n[{idx:02d}/{len(matched_pairs)}] Evaluating {q_id} [{domain.upper()}] - {topic}")
        print(f"  Report ID: {report.id}")
        print(f"  Evaluating Tier 1 (Structural) & Tier 2 (Semantic VeriFact-CoT)...")

        repeat_evals = [
            await evaluate_full_report(report=report, exemplar_store=exemplar_store, validator_engine=validator)
            for _ in range(max(1, repeats))
        ]
        full_eval = repeat_evals[-1]  # structure is deterministic; the judge scores are averaged over the repeats

        vcr = full_eval.structural_scores.valid_citation_ratio
        bc = full_eval.structural_scores.bibliography_coverage
        pcr = full_eval.structural_scores.phantom_citation_rate
        rsp = full_eval.structural_scores.reference_section_parity
        cp = sum(e.semantic_scores.citation_precision for e in repeat_evals) / len(repeat_evals)
        cr = sum(e.semantic_scores.citation_recall for e in repeat_evals) / len(repeat_evals)
        _, parsed = evaluate_structural_integrity(report)
        extra = report_metrics(report, parsed)

        print(f"  -> Scores: VCR={vcr*100:.1f}% | BC={bc*100:.1f}% | RSP={'TRUE' if rsp else 'FALSE'} | CP={cp:.3f} | CR={cr:.3f}")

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
            "cp": cp,
            "cr": cr,
            "repeat_cp": [e.semantic_scores.citation_precision for e in repeat_evals],
            "repeat_cr": [e.semantic_scores.citation_recall for e in repeat_evals],
            "total_claims": full_eval.semantic_scores.total_claims_evaluated,
            "supported_claims": full_eval.semantic_scores.supported_claims_count,
            "total_attributions": full_eval.semantic_scores.total_attributions_evaluated,
            "supported_attributions": full_eval.semantic_scores.supported_attributions_count,
            **extra,
        })

        # Deep BC Analysis: collect uncited paper details
        uncited_labels = full_eval.structural_scores.parity_details.get("uncited_body_labels", [])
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

        # Deep CP & CR Analysis: sentence-level CoT reasoning and premise trace
        sentence_traces: list[dict[str, Any]] = []
        for s_eval in full_eval.sentence_evaluations:
            attributions_data: list[dict[str, Any]] = []
            for a in s_eval.attributions:
                attributions_data.append({
                    "citation_label": a.citation_label,
                    "paper_id": a.paper_id,
                    "paper_title": a.paper_title,
                    "premise_text": a.premise_text,
                    "verdict": a.verdict,
                    "confidence": a.confidence,
                    "cot_reasoning": a.cot_reasoning,
                    "evidence_snippet": a.evidence_snippet,
                })

            sentence_traces.append({
                "sentence_id": s_eval.sentence_id,
                "raw_text": s_eval.raw_text,
                "clean_hypothesis": s_eval.clean_hypothesis,
                "citation_labels": s_eval.citation_labels,
                "has_valid_support": s_eval.has_valid_support,
                "sentence_precision": round(s_eval.sentence_precision, 4),
                "attributions": attributions_data,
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
                "cp": cp,
                "cr": cr,
                "total_claims": full_eval.semantic_scores.total_claims_evaluated,
                "supported_claims": full_eval.semantic_scores.supported_claims_count,
                "total_attributions": full_eval.semantic_scores.total_attributions_evaluated,
                "supported_attributions": full_eval.semantic_scores.supported_attributions_count,
                "contradicted_attributions": full_eval.semantic_scores.contradicted_attributions_count,
                "neutral_attributions": full_eval.semantic_scores.neutral_attributions_count,
            },
            "bc_analysis": {
                "cited_paper_count": full_eval.structural_scores.cited_paper_count,
                "available_paper_count": full_eval.structural_scores.available_paper_count,
                "cited_labels": full_eval.structural_scores.parity_details.get("cited_body_labels", []),
                "uncited_papers": uncited_papers,
            },
            "cp_cr_sentence_traces": sentence_traces,
        })

    # 1. Overall Metrics
    overall_metrics = calculate_metrics_group(reports_evaluated)

    # 2. Domain-stratified Breakdown
    domain_groups: dict[str, list[dict[str, Any]]] = {}
    for r in reports_evaluated:
        d = r["domain"]
        domain_groups.setdefault(d, []).append(r)

    domain_breakdown: dict[str, dict[str, Any]] = {}
    for d, group_reports in sorted(domain_groups.items()):
        domain_breakdown[d] = calculate_metrics_group(group_reports)

    # 3. Final Summary Structure
    summary = {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluator_model": "gemini/gemini-2.5-flash",
        "sample_count": len(reports_evaluated),
        "overall_metrics": overall_metrics,
        "domain_breakdown": domain_breakdown,
        "arm": arm,
        "repeats": repeats,
        "scorecard": {
            "configuration": arm,
            "VCR": f"{overall_metrics['mean_vcr'] * 100:.1f}%",
            "BC": f"{overall_metrics['mean_bc'] * 100:.1f}%",
            "RSP": f"{overall_metrics['rsp_parity_rate'] * 100:.1f}%",
            "Citation_Precision_CP": f"{overall_metrics['mean_citation_precision']:.3f}",
            "Citation_Recall_CR": f"{overall_metrics['mean_citation_recall']:.3f}",
        },
        "detailed_reports": reports_evaluated,
    }

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 4. Save detailed debugging log (silent in background)
    log_file_path = save_detailed_evaluation_log(
        detailed_eval_records=detailed_eval_records,
        overall_metrics=overall_metrics,
        domain_breakdown=domain_breakdown,
        evaluator_model="gemini/gemini-2.5-flash",
        log_dir=log_dir,
    )

    # Print Final Scorecard
    print("\n" + "=" * 75)
    print(f"      VERA BENCHMARK SUMMARY REPORT  [{arm}]")
    print("=" * 75)
    print(f"Total Evaluated Samples:     {len(reports_evaluated)}")
    print(f"Valid Citation Ratio (VCR):  {overall_metrics['mean_vcr'] * 100:.1f}%")
    print(f"Bibliography Coverage (BC):  {overall_metrics['mean_bc'] * 100:.1f}%")
    print(f"Phantom Citation Rate (PCR): {overall_metrics['mean_pcr'] * 100:.1f}%")
    print(f"Ref Section Parity (RSP):    {overall_metrics['rsp_parity_rate'] * 100:.1f}%")
    print(f"Citation Precision (CP):     {overall_metrics['mean_citation_precision']:.3f} (AutoSurvey: 0.623, DeepSurvey: 0.681)")
    print(f"Citation Recall (CR):        {overall_metrics['mean_citation_recall']:.3f} (AutoSurvey: 0.648, DeepSurvey: 0.728)")
    print("-" * 75)
    print("DOMAIN-STRATIFIED BREAKDOWN:")
    for d, m in domain_breakdown.items():
        print(f"  • {d.upper():<14} ({m['sample_count']:02d} samples): CP = {m['mean_citation_precision']:.3f} | CR = {m['mean_citation_recall']:.3f} | BC = {m['mean_bc']*100:.1f}%")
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
        default=3,
        help="Số lần chấm judge cho mỗi report; điểm CP/CR là trung bình (mặc định 3).",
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
