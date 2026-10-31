#!/usr/bin/env python3
"""CLI utility to evaluate research reports stored in SQLite database."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from app.config import Settings
from app.evaluation import (
    FullCitationEvaluationReport,
    ParsedMarkdownReport,
    StructuralIntegrityScores,
    evaluate_full_report,
    evaluate_structural_integrity,
)
from app.models import ResearchReport
from app.store import SQLiteReportStore


def format_report_evaluation(
    report: ResearchReport,
    scores: StructuralIntegrityScores,
    parsed: ParsedMarkdownReport,
    synthesis_metrics: Optional[dict[str, Optional[float]]] = None,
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

    # 1. Structural Integrity Scorecard
    lines.append("1. BẢNG ĐIỂM TÍNH TOÀN VẸN CẤU TRÚC (STRUCTURAL INTEGRITY):")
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

    # 2. Multi-source Synthesis Scorecard
    if synthesis_metrics:
        lines.append("2. BẢNG ĐIỂM TỔNG HỢP ĐA NGUỒN & CHẤT LƯỢNG (SYNTHESIS & TRACE):")
        mps = synthesis_metrics.get("multi_paper_share", 0.0) or 0.0
        cd = synthesis_metrics.get("citation_density", 0.0) or 0.0
        words = synthesis_metrics.get("words", 0.0) or 0.0
        cited_s = synthesis_metrics.get("cited_sentences", 0.0) or 0.0
        leakage = synthesis_metrics.get("leakage_rate")

        lines.append(f"  • Multi-Paper Sentence Share:     {mps*100:5.1f}%  [INFO]  (Tỷ lệ câu tổng hợp >= 2 bài)")
        lines.append(f"  • Citation Density:               {cd:5.2f}   [INFO]  (Số nhãn cite / câu)")
        lines.append(f"  • Cited Sentences:                {int(cited_s):<5}  [INFO]  (Số câu mang trích dẫn)")
        lines.append(f"  • Total Words:                    {int(words):<5}  [INFO]  (Độ dài thân bài)")
        if leakage is not None:
            lines.append(f"  • Section Leakage Rate:           {leakage*100:5.1f}%  [INFO]  (Trích dẫn ngoài phân mục)")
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
        lines.append(f"5. BÓC TÁCH TỪNG CÂU VÀ TRÍCH DẪN ({len(parsed.sentences)} CÂU):")
        for s in parsed.sentences:
            cite_str = f"[{', '.join(s.citation_labels)}]" if s.citation_labels else "[Không cite]"
            lines.append(f"  [{s.sentence_id:02d}] {cite_str}")
            lines.append(f"       Raw:   {s.text}")
            lines.append(f"       Clean: {s.clean_text}")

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
    print("\nĐể đánh giá báo cáo nào, hãy chạy: python eval_report.py <report_id>")


def evaluate_and_print(
    report: ResearchReport,
    verbose: bool,
) -> None:
    """Run deterministic structural and synthesis evaluation."""
    scores, parsed = evaluate_structural_integrity(report)
    full_eval = evaluate_full_report(report)
    output = format_report_evaluation(
        report=report,
        scores=scores,
        parsed=parsed,
        synthesis_metrics=full_eval.synthesis_metrics,
        verbose=verbose,
    )
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá tính toàn vẹn cấu trúc và tổng hợp đa nguồn cho báo cáo trong DB."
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
        default=None,
        help="Không còn sử dụng (giữ tương thích CLI; hệ thống đánh giá cấu trúc và tổng hợp tự động).",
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
        help="Hiển thị chi tiết từng câu văn và nhãn trích dẫn.",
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

    evaluate_and_print(
        report=report,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
