#!/usr/bin/env python3
"""Automated batch runner to execute benchmark questions sequentially via ResearchPipeline."""

from __future__ import annotations

import numpy  # Must be imported before dspy to avoid lazy_import circular dependency

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from app.config import Settings, get_settings
from app.models import ResearchReport, StatusEvent
from app.services.pipeline import ResearchPipeline
from app.store import SQLiteReportStore


class BenchmarkProgressLogger:
    """Pretty logger for pipeline progress events during batch execution."""

    def __init__(self, q_id: str, total: int, current_idx: int) -> None:
        self.q_id = q_id
        self.total = total
        self.current_idx = current_idx
        self.start_time = time.time()

    async def on_status(self, event: StatusEvent) -> None:
        elapsed = time.time() - self.start_time
        if event.event == "agent_started":
            print(f"    [{elapsed:4.1f}s] Starting {event.agent}...")
        elif event.event == "agent_completed":
            print(f"    [{elapsed:4.1f}s] ✓ Completed {event.agent}: {event.message}")
        elif event.event == "agent_progress" and event.data.get("warning"):
            print(f"    [{elapsed:4.1f}s] ⚠️  Warning: {event.message}")
        elif event.event == "error":
            print(f"    [{elapsed:4.1f}s] ✗ Error: {event.message}")


async def process_single_question(
    pipeline: ResearchPipeline,
    store: SQLiteReportStore,
    question_item: dict[str, str],
    current_idx: int,
    total_count: int,
    max_retries: int = 1,
) -> Optional[ResearchReport]:
    """Execute a single benchmark question with automatic retry capability."""
    q_id = question_item.get("id", f"Q{current_idx:02d}")
    domain = question_item.get("domain", "general")
    topic = question_item.get("topic", "")
    question_text = question_item["question"]

    print(f"\n[{current_idx:02d}/{total_count}] Processing {q_id} [{domain.upper()}] - {topic}")
    print(f"  Question: \"{question_text}\"")

    total_attempts = 1 + max_retries

    for attempt in range(1, total_attempts + 1):
        if attempt > 1:
            print(f"  [RETRY {attempt}/{total_attempts}] Retrying {q_id} after previous failure...")

        report_id = str(uuid4())
        logger = BenchmarkProgressLogger(q_id, total_count, current_idx)

        try:
            report: ResearchReport = await pipeline.run(
                report_id=report_id,
                question=question_text,
                status=logger.on_status,
            )

            # Persist to SQLite database
            store.save(report)
            paper_count = len(report.papers)
            ref_count = len(report.references)
            print(f"  ✓ Success: Saved report {report.id[:8]} to DB ({paper_count} papers retrieved, {ref_count} cited references).")
            return report

        except Exception as exc:
            print(f"  ✗ Failed attempt {attempt}/{total_attempts} for {q_id}: {exc}")
            if attempt < total_attempts:
                print("  Waiting 3 seconds before retrying...")
                await asyncio.sleep(3)

    print(f"  ❌ {q_id} failed after {total_attempts} attempts. Moving to next question.")
    return None


async def run_benchmark_batch(
    questions_file: str,
    db_path: str,
    limit: Optional[int] = None,
    start_id: Optional[str] = None,
    delay_between_questions: float = 3.0,
    max_retries: int = 1,
    skip_existing: bool = False,
) -> None:
    """Run sequential benchmark questions through the standard research pipeline."""
    q_path = Path(questions_file)
    if not q_path.exists():
        print(f"[ERROR] Questions file not found at: {q_path.resolve()}")
        sys.exit(1)

    with open(q_path, "r", encoding="utf-8") as f:
        questions: list[dict[str, str]] = json.load(f)

    if start_id:
        idx_start = next((i for i, q in enumerate(questions) if q.get("id") == start_id), None)
        if idx_start is not None:
            questions = questions[idx_start:]
        else:
            print(f"[WARN] Start ID '{start_id}' not found. Starting from beginning.")

    if limit is not None:
        questions = questions[:limit]

    total = len(questions)
    print("=" * 75)
    print("         VERA BATCH BENCHMARK PIPELINE RUNNER")
    print("=" * 75)
    print(f"Questions to run:   {total}")
    print(f"Database target:    {db_path}")
    print(f"Delay between runs: {delay_between_questions}s")
    print(f"Max retries:        {max_retries}")
    print(f"Skip existing:      {skip_existing}")
    print("=" * 75)

    settings = get_settings()
    pipeline = ResearchPipeline(settings)
    store = SQLiteReportStore(db_path)

    # Collect existing questions if skip_existing is enabled
    existing_questions: set[str] = set()
    if skip_existing:
        all_existing = store.list_reports(limit=500)
        existing_questions = {s.question.strip().lower() for s in all_existing}
        print(f"[INFO] Found {len(existing_questions)} existing reports in DB.")

    successful_count = 0
    skipped_count = 0
    failed_count = 0

    batch_start_time = time.time()

    for idx, q_item in enumerate(questions, start=1):
        q_text = q_item["question"].strip()

        if skip_existing and q_text.lower() in existing_questions:
            print(f"\n[{idx:02d}/{total}] Skipping {q_item.get('id', 'Q')} - Report already exists in DB.")
            skipped_count += 1
            continue

        q_start_time = time.time()

        result = await process_single_question(
            pipeline=pipeline,
            store=store,
            question_item=q_item,
            current_idx=idx,
            total_count=total,
            max_retries=max_retries,
        )

        if result is not None:
            successful_count += 1
            existing_questions.add(q_text.lower())
        else:
            failed_count += 1

        # Dynamic rate-limit delay: ensure minimum interval between query starts
        if idx < total:
            q_elapsed = time.time() - q_start_time
            remaining_delay = max(0.0, delay_between_questions - q_elapsed)
            if remaining_delay > 0:
                print(f"  Resting {remaining_delay:.1f}s to satisfy {delay_between_questions}s min interval...")
                await asyncio.sleep(remaining_delay)
            else:
                print(f"  Query took {q_elapsed:.1f}s (>= {delay_between_questions}s min interval). Proceeding immediately.")

    total_elapsed = time.time() - batch_start_time
    minutes = int(total_elapsed // 60)
    seconds = int(total_elapsed % 60)

    print("\n" + "=" * 75)
    print("                 BATCH EXECUTION COMPLETED")
    print("=" * 75)
    print(f"Total processed:  {total}")
    print(f"Successful:       {successful_count}")
    print(f"Skipped:          {skipped_count}")
    print(f"Failed:           {failed_count}")
    print(f"Total Time:       {minutes}m {seconds}s")
    print("=" * 75)
    print(f"To evaluate reports, run: python -m app.evaluation.eval_runner\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy tự động các câu hỏi benchmark qua ResearchPipeline và lưu vào SQLite DB."
    )
    parser.add_argument(
        "--questions-file",
        default="app/evaluation/data/benchmark_questions.json",
        help="Đường dẫn file JSON chứa 25 câu hỏi benchmark.",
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
        help="Giới hạn số câu hỏi cần chạy (dùng để test dry-run, ví dụ --limit 2).",
    )
    parser.add_argument(
        "--start-id",
        type=str,
        default=None,
        help="Bắt đầu từ ID câu hỏi chỉ định (ví dụ --start-id Q05).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Thời gian nghỉ (giây) giữa 2 câu hỏi liên tiếp (mặc định: 3.0s).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Số lần retry tối đa cho mỗi câu hỏi nếu gặp lỗi (mặc định: 1 retry).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Bỏ qua các câu hỏi đã có sẵn báo cáo trong database.",
    )

    args = parser.parse_args()
    settings = get_settings()
    db_path = args.db_path or settings.report_db_path

    asyncio.run(
        run_benchmark_batch(
            questions_file=args.questions_file,
            db_path=db_path,
            limit=args.limit,
            start_id=args.start_id,
            delay_between_questions=args.delay,
            max_retries=args.max_retries,
            skip_existing=args.skip_existing,
        )
    )


if __name__ == "__main__":
    main()
