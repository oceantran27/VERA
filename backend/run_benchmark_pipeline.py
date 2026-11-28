#!/usr/bin/env python3
"""Automated batch runner to execute benchmark questions sequentially via ResearchPipeline.

Arms (DEC-EVAL-03): `vera-core` is the default pipeline; `baseline-outline` gives the sectioned writer the raw abstracts
of the same outline (WRITER_EVIDENCE=abstracts); `vera-notes` also gives the writer the planner's note of each paper
(WRITER_PAPER_NOTES=true). Each arm writes to its own SQLite file (`data/bench_<arm>.db`).
`Baseline-Flat` is the original flat pipeline and is run from a git worktree (see the run-pipeline skill).
`--search-only` checks every question against the search at N=20 without calling the rest of the pipeline.
"""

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

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.llm import complete_text, dspy_context, llm_usage_mark, llm_usage_since
from app.models import Paper, ReportReference, ResearchReport, SearchResults, StatusEvent
from app.services.pipeline import ResearchPipeline
from app.services.sentence_units import sentences_as_units
from app.services.search import PAPER_LIMIT, SearchAgent
from scripts.external_baselines import external_usage_mark, external_usage_since
from app.store import SQLiteReportStore

# Pipeline arms: (use_edges, use_outline, use_frame, writer variant). `vera` is the main configuration (six agents, DEC-ARCH-39);
# `vera-noframe` is the five-step configuration; the ablations of the edges and the graph exist on both (`vera-noframe-*` were
# measured first). `vera-noedges` writes with the variant "other-a", written for groups without a given relation and selected and
# frozen by DEC-EVAL-36; `vera-nograph` keeps the writer `v9`.
PIPELINE_ARMS = {
    "vera": (True, True, True, "v9"),
    "vera-noframe": (True, True, False, "v9"),
    "vera-noedges": (False, True, True, "other-a"),
    "vera-nograph": (False, False, True, "v9"),
    "vera-noframe-noedges": (False, True, False, "v9"),
    "vera-noframe-nograph": (False, False, False, "v9"),
}
ARMS = (*PIPELINE_ARMS, "vera-direct", "vera-direct-d2", "vera-direct-d3", "litllm", "grasp-lite", "surveygraph-lite", "surveygraph-short", "lean-edge", "lean-sent")
DIRECT_ARMS = ("vera-direct", "vera-direct-d2", "vera-direct-d3")  # no VERA step at all: one prompt with the question and the papers (needs --papers-file)
DIRECT_PROMPT_OF_ARM = {"vera-direct": "d1", "vera-direct-d2": "d2", "vera-direct-d3": "d3"}
BASELINE_ARMS = ("litllm", "grasp-lite", "surveygraph-lite", "surveygraph-short")  # external baselines of DEC-EVAL-38 and DEC-EVAL-39 (scripts/external_baselines.py); need --papers-file
LEAN_ARMS = ("lean-edge", "lean-sent")  # evidence = original sentences of the given papers (needs --papers-file)
SEARCH_CHECK_PATH = "app/evaluation/data/benchmark_search_check.json"
MIN_PAPERS = 10  # design section 7: a question needs at least this many papers with an abstract


class GivenPapersSearch:
    """Search stand-in for the OARelatedWork runs: returns the cited papers of the target paper, keyed by question text."""

    def __init__(self, papers_file: str) -> None:
        raw = json.loads(Path(papers_file).read_text(encoding="utf-8"))
        self.papers = {question: [Paper(**paper) for paper in papers] for question, papers in raw.items()}

    async def run(self, question: str, limit: int = PAPER_LIMIT) -> SearchResults:
        return SearchResults(papers=self.papers[question][:limit])


CACHE_PATH_FIELDS = ("search_plan_cache_path", "search_rerank_cache_path", "outline_cache_path", "edge_plan_cache_path", "frame_cache_path")


def without_caches(settings):
    """Settings with every answer cache switched off (a `None` path is neither read nor written)."""
    return settings.model_copy(update={field: None for field in CACHE_PATH_FIELDS})


def combined_usage(usage_mark: int, external_mark: dict) -> dict:
    """LLM usage of one question: the calls VERA makes (DSPy history) plus the calls the repositories of `grasp-lite` and `surveygraph-lite` make."""
    usage = llm_usage_since(usage_mark)
    external = external_usage_since(external_mark)
    for key in ("calls", "prompt_tokens", "completion_tokens", "cost"):
        usage[key] += external[key]
    if "unpriced_models" in external:
        usage["unpriced_models"] = external["unpriced_models"]
    return usage


def append_usage_row(path: str, arm: str, question_id: str, report_id: str, seconds: float, usage: dict) -> None:
    """One JSON line per answered question: wall seconds of the question (retries included) and the LLM usage it made."""
    row = {"arm": arm, "id": question_id, "report_id": report_id, "seconds": round(seconds, 2), **usage}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_questions(questions_file: str, start_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict[str, str]]:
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
    return questions


async def run_search_check(
    questions_file: str,
    output_path: str = SEARCH_CHECK_PATH,
    limit: Optional[int] = None,
    start_id: Optional[str] = None,
    delay: float = 3.0,
) -> list[dict]:
    """Run only the search for each question and record how many papers (with an abstract) it returns.

    The output file is rewritten after every question. A question that already has a row without an error is
    skipped, so a rerun only repeats the questions that failed or were never reached.
    """
    questions = load_questions(questions_file, start_id, limit)
    settings = get_settings()
    agent = SearchAgent(settings.semantic_scholar_api_key, settings=settings, embedder=EmbeddingService(settings))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    for index, item in enumerate(questions, start=1):
        done = next((row for row in rows if row["id"] == item.get("id")), None)
        if done is not None and "error" not in done:
            print(f"[{index:02d}/{len(questions)}] {done['id']} {done['topic']}: already checked, skipped")
            continue
        try:
            with dspy_context(settings):
                results = await agent.run(item["question"], limit=PAPER_LIMIT)
            with_abstract = sum(1 for paper in results.papers if (paper.abstract or "").strip())
            row = {"id": item.get("id"), "topic": item.get("topic"), "papers": len(results.papers), "with_abstract": with_abstract}
        except Exception as exc:  # per-question fault isolation: record and continue
            row = {"id": item.get("id"), "topic": item.get("topic"), "papers": 0, "with_abstract": 0, "error": str(exc)[:200]}
        row["enough"] = row["with_abstract"] >= MIN_PAPERS
        row["full"] = row["with_abstract"] >= PAPER_LIMIT
        if done is not None:
            rows[rows.index(done)] = row
        else:
            rows.append(row)
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{index:02d}/{len(questions)}] {row['id']} {row['topic']}: {row['with_abstract']}/{row['papers']} with abstract")
        await asyncio.sleep(delay)
    errored = [row["id"] for row in rows if "error" in row]
    short = [row["id"] for row in rows if not row["enough"] and "error" not in row]
    checked = len(rows) - len(errored)
    print(f"\nReached {MIN_PAPERS}+ papers: {checked - len(short)}/{checked}; reached {PAPER_LIMIT}: {sum(1 for r in rows if r['full'])}/{checked}")
    if errored:
        print(f"Failed, rerun to retry only these: {', '.join(errored)}")
    if short:
        print(f"Below {MIN_PAPERS} papers (ask the author before replacing any question): {', '.join(short)}")
    print(f"Saved to {out.resolve()}")
    return rows


# Arms `vera-direct` and `vera-direct-d2`: the naive baseline of the thesis. After the papers are given, P1-P4 are skipped and
# one plain prompt gets the question and every title and abstract and writes the section with [Rn] labels; code adds the
# reference list. `d1` deliberately has no rule to cover every paper or to stay inside the abstracts, because a naive
# baseline would not have them. `d2` is `d1` plus one rule, to cite every paper (the sensitivity check of the coverage result).
DIRECT_PROMPT_VERSION = "d1"
DIRECT_PROMPT = """### 1. ROLE
You are a researcher who writes the related-work section of a paper.

### 2. TASK
Write a related-work section that answers the research question, using the papers listed under INPUT. Cite a paper with its label in square brackets, for example [R3], or [R1, R4] for several papers.

### 3. RULES
1. Use only the labels shown under INPUT.
2. Write plain prose paragraphs; headings are allowed.
3. Do not write a reference list.

### 4. INPUT
Question: <<QUESTION>>

Papers:
<<PAPERS>>
"""
DIRECT_PROMPTS = {
    "d1": DIRECT_PROMPT,
    "d2": DIRECT_PROMPT.replace(
        "3. Do not write a reference list.\n", "3. Do not write a reference list.\n4. Cite every paper listed under INPUT at least once.\n", 1
    ),
    # d3 (DEC-EVAL-36): the strong single call. Same role, task and input as d1; the rules carry the writing rules of the group
    # writer (stay inside the abstracts, label placement, join papers only on a stated relation) and the coverage rule of d2.
    "d3": DIRECT_PROMPT.replace(
        "### 3. RULES\n1. Use only the labels shown under INPUT.\n2. Write plain prose paragraphs; headings are allowed.\n3. Do not write a reference list.\n",
        "### 3. RULES\n"
        "1. Use only the labels shown under INPUT. Cite every paper listed under INPUT at least once.\n"
        "2. State only what the abstracts of the cited papers say. Do not invent research gaps, limitations, improvements of one paper over another, or numbers.\n"
        "3. Place each label immediately after the clause that paper's abstract supports. Put several labels together, as [R1, R2], only for a statement that every cited paper's abstract makes in the same terms.\n"
        "4. Join two papers in one sentence only when their abstracts state a relation: the same idea or finding, opposing claims on one axis, one extending the other, or different approaches to one named problem. Otherwise write a separate sentence for each; never join papers by \"while\", \"whereas\", \"both\" or \"similarly\" alone.\n"
        "5. Write plain prose paragraphs; headings are allowed. Do not write a reference list.\n",
        1,
    ),
}


def build_direct_prompt(question: str, papers: list[Paper], version: str = "d1") -> str:
    blocks = []
    for index, paper in enumerate(papers, start=1):
        year = f" ({paper.year})" if paper.year is not None else ""
        blocks.append(f"[R{index}] {paper.title}{year}\nAbstract: {(paper.abstract or '').strip()}")
    return DIRECT_PROMPTS[version].replace("<<QUESTION>>", question).replace("<<PAPERS>>", "\n\n".join(blocks))


def build_direct_report(question: str, papers: list[Paper], text: str, version: str = "d1") -> ResearchReport:
    """The report of the direct arm: the model's prose without any reference list it may have written, plus the reference
    lines of the cited labels that exist, built by code. No units, outline or edges; `writer_trace` stays empty."""
    from app.utils.sentence_tokenizer import extract_citation_labels

    body = text.split("## References", 1)[0].strip()
    paper_of_label = {f"R{index}": paper for index, paper in enumerate(papers, start=1)}
    cited = sorted({label for label in extract_citation_labels(body) if label in paper_of_label}, key=lambda label: int(label[1:]))
    lines = []
    for label in cited:
        paper = paper_of_label[label]
        line = f"- [{label}] {paper.title}" + (f" ({paper.year})" if paper.year is not None else "")
        lines.append(line + (f". {paper.url}" if paper.url else ""))
    return ResearchReport(
        question=question,
        papers=papers,
        related_work_markdown=body + "\n\n## References\n\n" + "\n".join(lines),
        references=[
            ReportReference(label=label, paper_id=paper.id, title=paper.title, source=paper.source, year=paper.year, url=paper.url)
            for label, paper in paper_of_label.items()
        ],
        writer_diagnostics={"planner": "direct", "direct_prompt_version": version},
    )


async def process_direct_question(
    settings,
    store: SQLiteReportStore,
    question_item: dict[str, str],
    papers: list[Paper],
    current_idx: int,
    total_count: int,
    max_retries: int = 1,
    version: str = "d1",
) -> Optional[ResearchReport]:
    """Arms `vera-direct` and `vera-direct-d2`: one LLM call per question, with the same retry rule as the pipeline arms."""
    q_id = question_item.get("id", f"Q{current_idx:02d}")
    question = question_item["question"]
    print(f"\n[{current_idx:02d}/{total_count}] Processing {q_id} (direct {version}, {len(papers)} papers)")
    prompt = build_direct_prompt(question, papers, version)
    for attempt in range(1, 2 + max_retries):
        try:
            text = await asyncio.to_thread(complete_text, settings, prompt)
            report = build_direct_report(question, papers, text, version)
            store.save(report)
            print(f"  ✓ Success: Saved report {report.id[:8]} to DB.")
            return report
        except Exception as exc:
            print(f"  ✗ Failed attempt {attempt}/{1 + max_retries} for {q_id}: {exc}")
            if attempt < 1 + max_retries:
                await asyncio.sleep(3)
    print(f"  ❌ {q_id} failed. Moving to next question.")
    return None


async def process_baseline_question(
    settings,
    store: SQLiteReportStore,
    question_item: dict[str, str],
    papers: list[Paper],
    current_idx: int,
    total_count: int,
    max_retries: int = 1,
    arm: str = "litllm",
) -> Optional[ResearchReport]:
    """Arms `litllm`, `grasp-lite`, `surveygraph-lite` and `surveygraph-short` (DEC-EVAL-38, DEC-EVAL-39): the baseline's text with `[Rk]` labels, saved as a direct-arm report."""
    from scripts.external_baselines import build_litllm_prompt, numeric_to_r_labels, run_grasp_lite, run_surveygraph_lite, run_surveygraph_short

    q_id = question_item.get("id", f"Q{current_idx:02d}")
    question = question_item["question"]
    print(f"\n[{current_idx:02d}/{total_count}] Processing {q_id} ({arm}, {len(papers)} papers)")
    for attempt in range(1, 2 + max_retries):
        try:
            if arm == "litllm":
                text, dropped = numeric_to_r_labels(await asyncio.to_thread(complete_text, settings, build_litllm_prompt(question, papers)), len(papers))
                diagnostics = {"dropped_labels": dropped}
            elif arm == "grasp-lite":
                text, diagnostics = await run_grasp_lite(settings, question, papers)
            elif arm == "surveygraph-lite":
                text, diagnostics = await run_surveygraph_lite(settings, question, papers)
            else:
                text, diagnostics = await run_surveygraph_short(settings, question, papers)
            report = build_direct_report(question, papers, text, arm)
            report.writer_diagnostics = {"planner": arm, **diagnostics}
            store.save(report)
            print(f"  ✓ Success: Saved report {report.id[:8]} to DB.")
            return report
        except Exception as exc:
            print(f"  ✗ Failed attempt {attempt}/{1 + max_retries} for {q_id}: {exc}")
            if attempt < 1 + max_retries:
                await asyncio.sleep(3)
    print(f"  ❌ {q_id} failed. Moving to next question.")
    return None


class BenchmarkProgressLogger:
    """Pretty logger for pipeline progress events during batch execution."""

    def __init__(self, q_id: str, total: int, current_idx: int) -> None:
        self.q_id = q_id
        self.total = total
        self.current_idx = current_idx
        self.start_time = time.time()

    async def on_status(self, event: StatusEvent) -> None:
        # ResearchPipeline now handles formatted console logging and writes detailed Markdown logs.
        pass


def load_saved_extraction(store: SQLiteReportStore, question: str):
    """(units, []) of the newest report for this question in `store`, or None (OQ-24)."""
    wanted = question.strip().lower()
    matches = [s for s in store.list_reports(limit=10_000) if s.question.strip().lower() == wanted]
    if not matches:
        return None
    report = store.get(max(matches, key=lambda s: s.created_at).id)
    if report is None or not report.units:
        return None
    return report.units, []


async def process_single_question(
    pipeline: ResearchPipeline,
    store: SQLiteReportStore,
    question_item: dict[str, str],
    current_idx: int,
    total_count: int,
    max_retries: int = 1,
    extraction_store: Optional[SQLiteReportStore] = None,
    lean_papers: Optional[list[Paper]] = None,
) -> Optional[ResearchReport]:
    """Execute a single benchmark question with automatic retry capability."""
    q_id = question_item.get("id", f"Q{current_idx:02d}")
    domain = question_item.get("domain", "general")
    topic = question_item.get("topic", "")
    question_text = question_item["question"]

    print(f"\n[{current_idx:02d}/{total_count}] Processing {q_id} [{domain.upper()}] - {topic}")
    print(f"  Question: \"{question_text}\"")

    total_attempts = 1 + max_retries

    saved_extraction = None
    if extraction_store is not None:
        saved_extraction = load_saved_extraction(extraction_store, question_text)
        if saved_extraction is None:
            print(f"  ❌ {q_id}: no saved extraction for this question in the extraction database.")
            return None

    if lean_papers is not None:  # arm lean-sent: the original sentences are the evidence units, no concepts (refactor plan)
        saved_extraction = ([unit for paper in lean_papers for unit in sentences_as_units(paper.id, paper.abstract or "")], [])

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
                saved_extraction=saved_extraction,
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
    arm: str = "vera",
    papers_file: Optional[str] = None,
    extraction_db: Optional[str] = None,
    no_cache: bool = False,
    usage_out: Optional[str] = None,
) -> None:
    """Run sequential benchmark questions through the research pipeline in the given arm. `no_cache` ignores and does not
    write every answer cache (so each LLM step is really called); `usage_out` appends one JSON row per answered question
    with its seconds, LLM calls, tokens and cost (read by `scripts/run_cost.py`)."""
    questions = load_questions(questions_file, start_id, limit)

    total = len(questions)
    print("=" * 75)
    print("         VERA BATCH BENCHMARK PIPELINE RUNNER")
    print("=" * 75)
    print(f"Arm:                {arm}")
    print(f"Questions to run:   {total}")
    print(f"Database target:    {db_path}")
    print(f"Delay between runs: {delay_between_questions}s")
    print(f"Max retries:        {max_retries}")
    print(f"Skip existing:      {skip_existing}")
    print("=" * 75)

    settings = without_caches(get_settings()) if no_cache else get_settings()
    if no_cache:
        print("Caches:             off (every LLM step is called)")
    given_papers = GivenPapersSearch(papers_file) if papers_file else None
    if (arm in LEAN_ARMS or arm in DIRECT_ARMS or arm in BASELINE_ARMS) and given_papers is None:
        raise SystemExit(f"--arm {arm} needs --papers-file (the given papers are the input).")
    use_edges, use_outline, use_frame, writer_variant = PIPELINE_ARMS.get(arm, (True, True, False, "v9"))
    pipeline = ResearchPipeline(
        settings, search_agent=given_papers, use_edges=use_edges, use_outline=use_outline, use_frame=use_frame, writer_variant=writer_variant
    )
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteReportStore(db_path)
    extraction_store = SQLiteReportStore(extraction_db) if extraction_db else None
    if extraction_store is not None:
        print(f"Extraction reused from {extraction_db} (P0c-P3 are not run).")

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
        usage_mark = llm_usage_mark()
        external_mark = external_usage_mark()

        if arm in DIRECT_ARMS:
            result = await process_direct_question(
                settings, store, q_item, given_papers.papers[q_item["question"]][:PAPER_LIMIT], idx, total, max_retries,
                DIRECT_PROMPT_OF_ARM[arm],
            )
        elif arm in BASELINE_ARMS:
            result = await process_baseline_question(
                settings, store, q_item, given_papers.papers[q_item["question"]][:PAPER_LIMIT], idx, total, max_retries, arm
            )
        else:
            result = await process_single_question(
                pipeline=pipeline,
                store=store,
                question_item=q_item,
                current_idx=idx,
                total_count=total,
                max_retries=max_retries,
                extraction_store=extraction_store,
                lean_papers=given_papers.papers[q_item["question"]] if arm in LEAN_ARMS else None,
            )

        if result is not None:
            successful_count += 1
            existing_questions.add(q_text.lower())
            if usage_out:
                append_usage_row(usage_out, arm, q_item.get("id", f"Q{idx:02d}"), result.id, time.time() - q_start_time, combined_usage(usage_mark, external_mark))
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
    print(f"To evaluate reports, run: python -m app.evaluation.eval_runner --db-path {db_path} --arm {arm}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy tự động các câu hỏi benchmark qua ResearchPipeline và lưu vào SQLite DB."
    )
    parser.add_argument(
        "--questions-file",
        default="app/evaluation/data/benchmark_questions.json",
        help="Đường dẫn file JSON chứa các câu hỏi benchmark.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Đường dẫn SQLite database (mặc định data/bench_<arm>.db, mỗi arm một file).",
    )
    parser.add_argument(
        "--arm",
        choices=ARMS,
        default="vera",
        help="vera (mặc định, cấu hình chính sáu agent có khung query, DEC-ARCH-39), vera-noframe (năm agent, không khung), vera-noedges (prompt writer tùy biến cho nhóm không có quan hệ cho trước, DEC-EVAL-36), vera-nograph, vera-noframe-noedges, vera-noframe-nograph, vera-direct (một prompt, không có bước nào của VERA), vera-direct-d3 (một prompt mạnh), litllm, grasp-lite, surveygraph-lite và surveygraph-short (baseline ngoài, DEC-EVAL-38, DEC-EVAL-39), hoặc legacy aliases (lean-edge, lean-sent).",
    )
    parser.add_argument(
        "--papers-file",
        default=None,
        help="JSON {question: [Paper]} (scripts/oarw_prepare.py): use these papers instead of the search.",
    )
    parser.add_argument(
        "--extraction-db",
        default=None,
        help="SQLite database of an earlier vera-core run: reuse its units, roles, mentions and concepts per question (OQ-24) instead of recomputing P0c-P3. Needs the same papers (--papers-file).",
    )
    parser.add_argument(
        "--search-only",
        action="store_true",
        help="Chỉ chạy bước tìm kiếm cho từng câu hỏi (N=20) và ghi số bài có abstract; không chạy phần còn lại.",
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
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Không đọc và không ghi mọi cache câu trả lời (kế hoạch tìm kiếm, xếp hạng lại, dàn ý, cạnh, khung), để mỗi bước LLM được gọi thật; dùng khi đo chi phí.",
    )
    parser.add_argument(
        "--usage-out",
        default=None,
        help="Ghi thêm một dòng JSON cho mỗi câu hỏi trả lời được (giây, số lời gọi, token, chi phí); `scripts/run_cost.py` đọc tệp này.",
    )

    args = parser.parse_args()
    if args.search_only:
        asyncio.run(run_search_check(args.questions_file, limit=args.limit, start_id=args.start_id, delay=args.delay))
        return
    db_path = args.db_path or f"data/bench_{args.arm}.db"

    asyncio.run(
        run_benchmark_batch(
            questions_file=args.questions_file,
            db_path=db_path,
            limit=args.limit,
            start_id=args.start_id,
            delay_between_questions=args.delay,
            max_retries=args.max_retries,
            skip_existing=args.skip_existing,
            arm=args.arm,
            papers_file=args.papers_file,
            extraction_db=args.extraction_db,
            no_cache=args.no_cache,
            usage_out=args.usage_out,
        )
    )


if __name__ == "__main__":
    main()
