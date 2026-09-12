#!/usr/bin/env python3
"""CLI utility to evaluate research reports stored in SQLite database."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

from app.config import Settings
from app.evaluation import (
    ContextValidatorEngine,
    ParsedMarkdownReport,
    StructuralIntegrityScores,
    VectorExemplarStore,
    evaluate_full_report,
    evaluate_structural_integrity,
)
from app.evaluation.eval_models import (
    FullCitationEvaluationReport,
    SemanticReliabilityScores,
    SentenceAttributionEval,
)
from app.models import ResearchReport
from app.store import SQLiteReportStore


def format_report_evaluation(
    report: ResearchReport,
    scores: StructuralIntegrityScores,
    parsed: ParsedMarkdownReport,
    semantic_scores: Optional[SemanticReliabilityScores] = None,
    sentence_evals: Optional[list[SentenceAttributionEval]] = None,
    verbose: bool = False,
) -> str:
    """Format evaluation results into a clean terminal report."""
    lines: list[str] = []
    sep = "=" * 70
    sub_sep = "-" * 70

    lines.append(sep)
    lines.append("           VERA CITATION EVALUATION REPORT")
    lines.append(sep)
    lines.append(f"Report ID:    {report.id}")
    lines.append(f"Created At:   {report.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"Question:     {report.question}")
    lines.append(f"Paper Pool:   {len(report.papers)} papers retrieved")
    lines.append(sub_sep)

    # 1. Tier 1 Scorecard
    lines.append("1. BẢNG ĐIỂM TẦNG 1: TÍNH TOÀN VẸN CẤU TRÚC (STRUCTURAL INTEGRITY):")
    vcr_pct = scores.valid_citation_ratio * 100
    bc_pct = scores.bibliography_coverage * 100
    pcr_pct = scores.phantom_citation_rate * 100

    vcr_status = "[PASS]" if scores.valid_citation_ratio >= 0.9 else "[WARN]"
    pcr_status = "[PASS]" if scores.phantom_citation_rate == 0 else "[FAIL]"
    rsp_status = "[PASS]" if scores.reference_section_parity else "[FAIL]"

    lines.append(f"  • Valid Citation Ratio (VCR):     {vcr_pct:5.1f}%  {vcr_status}  ({scores.valid_body_citations}/{scores.total_body_citations} lượt cite hợp lệ)")
    lines.append(f"  • Bibliography Coverage (BC):     {bc_pct:5.1f}%  [INFO]  ({scores.cited_paper_count}/{scores.available_paper_count} bài được cite)")
    lines.append(f"  • Phantom Citation Rate (PCR):    {pcr_pct:5.1f}%  {pcr_status}  (Tỷ lệ cite nhãn ma)")
    lines.append(f"  • Reference Section Parity (RSP): {'TRUE':<6}  {rsp_status}  (Khớp mục ## References)")
    lines.append(sub_sep)

    # 2. Tier 2 Scorecard (if available)
    if semantic_scores is not None:
        lines.append("2. BẢNG ĐIỂM TẦNG 2: ĐỘ TIN CẬY NGỮ NGHĨA (SEMANTIC RELIABILITY):")
        cp_pct = semantic_scores.citation_precision * 100
        cr_pct = semantic_scores.citation_recall * 100

        cp_status = "[PASS]" if semantic_scores.citation_precision >= 0.7 else "[WARN]"
        cr_status = "[PASS]" if semantic_scores.citation_recall >= 0.7 else "[WARN]"

        lines.append(f"  • Citation Precision (CP):        {cp_pct:5.1f}%  {cp_status}  ({semantic_scores.supported_attributions_count}/{semantic_scores.total_attributions_evaluated} trích dẫn được support)")
        lines.append(f"  • Citation Recall (CR):           {cr_pct:5.1f}%  {cr_status}  ({semantic_scores.supported_claims_count}/{semantic_scores.total_claims_evaluated} câu có căn cứ hợp lệ)")
        lines.append(f"  • Contradiction Findings:         {semantic_scores.contradicted_attributions_count:<5}  [INFO]  (Số trích dẫn bị mâu thuẫn/refuted)")
        lines.append(f"  • Neutral / Unsupported Citations: {semantic_scores.neutral_attributions_count:<5}  [INFO]  (Số trích dẫn thiếu căn cứ)")
        lines.append(sub_sep)

    # 3. References Parity Details
    lines.append("3. KIỂM TRA MỤC THAM KHẢO (## REFERENCES PARITY):")
    if scores.reference_section_parity:
        lines.append("  ✓ Hoàn hảo: Danh mục tham khảo khớp 1-1 với các bài được cite trong thân bài.")
    else:
        details = scores.parity_details
        if details.get("missing_in_references"):
            lines.append(f"  ✗ Bài có cite trong bài nhưng THIẾU trong References: {details['missing_in_references']}")
        if details.get("phantom_in_references"):
            lines.append(f"  ✗ Nhãn 'ma' xuất hiện trong References: {details['phantom_in_references']}")
        if details.get("corrupted_metadata_labels"):
            lines.append(f"  ✗ Tiêu đề bị sai lệch / hallucinate trong References: {details['corrupted_metadata_labels']}")
    lines.append(sub_sep)

    # 4. Paper Citation Breakdown
    lines.append("4. PHÂN PHỐI TRÍCH DẪN THEO TỪNG BÀI BÁO:")
    citation_counts: dict[str, int] = {}
    for c in parsed.body_citation_labels:
        citation_counts[c] = citation_counts.get(c, 0) + 1

    for ref in report.references:
        count = citation_counts.get(ref.label, 0)
        status_text = f"Cite {count}x" if count > 0 else "Chưa cite"
        indicator = "✓" if count > 0 else "•"
        short_title = (ref.title[:55] + "...") if len(ref.title) > 55 else ref.title
        lines.append(f"  {indicator} [{ref.label}] ({status_text:<9}): {short_title} ({ref.year or 'N/A'})")

    # 5. Verbose Sentence-level breakdown
    if verbose:
        lines.append(sub_sep)
        lines.append(f"5. BÓC TÁCH TỪNG CÂU & NLI VERDICT ({len(parsed.sentences)} CÂU):")
        sentence_eval_map = {s.sentence_id: s for s in (sentence_evals or [])}

        for s in parsed.sentences:
            cite_str = f"[{', '.join(s.citation_labels)}]" if s.citation_labels else "[Không cite]"
            lines.append(f"  [{s.sentence_id:02d}] {cite_str}")
            lines.append(f"       Raw:   {s.text}")
            lines.append(f"       Clean: {s.clean_text}")

            s_eval = sentence_eval_map.get(s.sentence_id)
            if s_eval and s_eval.attributions:
                for attr in s_eval.attributions:
                    verdict_mark = "✓" if attr.verdict == "SUPPORTS" else ("✗" if attr.verdict == "CONTRADICTS" else "•")
                    lines.append(f"       -> [{attr.citation_label}] {verdict_mark} {attr.verdict} (conf: {attr.confidence:.2f})")
                    lines.append(f"          Reasoning: {attr.cot_reasoning}")

    lines.append(sep)
    return "\n".join(lines)


def list_reports(store: SQLiteReportStore, limit: int = 10) -> None:
    """List recent reports stored in the database."""
    summaries = store.list_reports(limit=limit)
    if not summaries:
        print("Chưa có báo cáo nào được lưu trong database.")
        print("Hãy chạy một lượt nghiên cứu trên Web (http://localhost:3000) hoặc qua API POST /research trước.")
        return

    print("=" * 80)
    print(f"{'#':<3} {'REPORT ID':<38} {'PAPERS':<7} {'CREATED AT':<20}")
    print("=" * 80)
    for idx, s in enumerate(summaries, start=1):
        dt_str = s.created_at.strftime("%Y-%m-%d %H:%M")
        print(f"{idx:<3} {s.id:<38} {s.paper_count:<7} {dt_str:<20}")
        print(f"    Q: {s.question}")
        print("-" * 80)
    print("\nĐể đánh giá báo cáo nào, hãy chạy: python eval_report.py <report_id> [--tier 1|2|all]")


async def evaluate_and_print(
    report: ResearchReport,
    tier: str,
    verbose: bool,
) -> None:
    """Run evaluation based on selected tier."""
    if tier == "1":
        scores, parsed = evaluate_structural_integrity(report)
        output = format_report_evaluation(report, scores, parsed, verbose=verbose)
        print(output)
    else:
        print("[INFO] Đang khởi chạy Tầng 2 Semantic Reliability (OpenAI gpt-4.1-mini)...")
        full_eval: FullCitationEvaluationReport = await evaluate_full_report(report)
        scores = full_eval.structural_scores
        parsed = ParsedMarkdownReport(body_text="", sentences=[])
        # Generate parsed representation for verbose
        _, parsed = evaluate_structural_integrity(report)
        output = format_report_evaluation(
            report=report,
            scores=scores,
            parsed=parsed,
            semantic_scores=full_eval.semantic_scores,
            sentence_evals=full_eval.sentence_evaluations,
            verbose=verbose,
        )
        print(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá độ tin cậy trích dẫn (Tầng 1 & Tầng 2) cho báo cáo trong DB."
    )
    parser.add_argument(
        "report_id",
        nargs="?",
        default=None,
        help="ID của báo cáo cần đánh giá (mặc định lấy báo cáo mới nhất).",
    )
    parser.add_argument(
        "-t",
        "--tier",
        choices=["1", "2", "all"],
        default="all",
        help="Chọn tầng đánh giá: 1 (Structural Integrity), 2 (Semantic Reliability), all (Cả hai). Mặc định là all.",
    )
    parser.add_argument(
        "-l",
        "--list",
        action="store_true",
        help="Xem danh sách 10 báo cáo gần nhất trong database.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Hiển thị chi tiết từng câu văn, lý luận CoT và phán quyết NLI.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Đường dẫn tùy chỉnh tới file database SQLite (mặc định đọc từ .env).",
    )

    args = parser.parse_args()

    settings = Settings()
    db_path = args.db_path or settings.report_db_path
    store = SQLiteReportStore(db_path)

    if args.list:
        list_reports(store)
        return

    # If no report_id provided, get the latest one
    target_id: Optional[str] = args.report_id
    if not target_id:
        recent = store.list_reports(limit=1)
        if not recent:
            print("Chưa có báo cáo nào trong database.")
            print("Hãy chạy một câu hỏi nghiên cứu trên Web hoặc qua API POST /research trước.")
            sys.exit(0)
        target_id = recent[0].id
        print(f"[INFO] Đang tự động đánh giá báo cáo mới nhất (ID: {target_id})...\n")

    report = store.get(target_id)
    if not report:
        print(f"[ERROR] Không tìm thấy báo cáo với ID: '{target_id}' trong database ({db_path}).")
        print("Chạy 'python eval_report.py --list' để xem danh sách các ID hợp lệ.")
        sys.exit(1)

    asyncio.run(
        evaluate_and_print(
            report=report,
            tier=args.tier,
            verbose=args.verbose,
        )
    )


if __name__ == "__main__":
    main()
