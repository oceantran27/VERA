"""Markdown log of one pipeline run (`logs/pipeline_runs/run_<time>_<id>.md`): the inputs and outputs of every agent, the
warnings and the final report, written as the run goes on, and optionally echoed to the console.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence, TextIO, Union

from pydantic import BaseModel

from app.llm import llm_usage_mark, llm_usage_since
from app.models import (
    Paper,
    RelatedWorkDraft,
    ResearchReport,
    SearchResults,
    SentenceUnit,
    SynthesisOutput,
)


def _safe_serialize(obj: Any) -> Any:
    """Recursively convert Pydantic models, datetimes, and complex types to JSON-serializable primitives."""
    if obj is None:
        return None
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, (datetime, Path)):
        return str(obj)
    if isinstance(obj, (list, tuple, set)):
        return [_safe_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _safe_serialize(v) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return obj


def _format_json(obj: Any) -> str:
    """Format any object as pretty JSON string with indent=2."""
    serializable = _safe_serialize(obj)
    return json.dumps(serializable, indent=2, ensure_ascii=False, default=str)


def _format_usage(usage: dict[str, float]) -> str:
    return (
        f"{int(usage['calls'])} calls, {int(usage['prompt_tokens'])} prompt tokens, "
        f"{int(usage['completion_tokens'])} completion tokens, cost {usage['cost']:.4f} USD"
    )


def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _now_detail_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class PipelineExecutionLogger:
    """Execution logger for ResearchPipeline that outputs clean, timestamped progress to the
    console and records full agent inputs/outputs to a timestamped Markdown log file.
    """

    def __init__(
        self,
        report_id: str,
        question: str,
        log_dir: str | Path = "logs/pipeline_runs",
        console_output: bool = True,
    ) -> None:
        """Create the log file of one run in `log_dir`; `console_output` also prints the steps."""
        self.report_id = report_id
        self.question = question
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.console_output = console_output

        timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"run_{timestamp_slug}_{report_id[:8]}.md"
        self.log_file_path = self.log_dir / self.filename

        self.start_time = time.time()
        self.agent_start_times: dict[str, float] = {}
        self.usage_marks: dict[str, int] = {}
        self.pipeline_mark = llm_usage_mark()
        self._file: Optional[TextIO] = None
        self._is_closed = False

        self._open_file()

    def _open_file(self) -> None:
        try:
            self._file = open(self.log_file_path, "w", encoding="utf-8")
        except Exception as exc:
            self._file = None
            if self.console_output:
                print(f"[{_now_str()}] ⚠️  Failed to create log file at {self.log_file_path}: {exc}", file=sys.stderr)

    def _write(self, text: str) -> None:
        if self._file and not self._file.closed:
            self._file.write(text)
            self._file.flush()

    def start_pipeline(self) -> None:
        """Write the header of the run log."""
        if self.console_output:
            print(f"[{_now_str()}] >>> RESEARCH PIPELINE STARTED")
            print(f"[{_now_str()}] Question: \"{self.question}\"")
            print(f"[{_now_str()}] Report ID: {self.report_id}")
            print(f"[{_now_str()}] Log File: {self.log_file_path}")

        header = (
            "# VERA Research Pipeline Execution Log\n\n"
            f"- **Report ID**: `{self.report_id}`\n"
            f"- **Started At**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (Local Time)\n"
            f"- **Research Question**: {self.question}\n"
            "- **Status**: RUNNING\n\n"
        )
        self._write(header)

    def start_agent(self, agent_name: str, step_num: int, total_steps: int, inputs: Optional[Any] = None) -> None:
        """Start the clock and the token count of an agent and write its section header with its inputs."""
        self.agent_start_times[agent_name] = time.time()
        self.usage_marks[agent_name] = llm_usage_mark()
        if self.console_output:
            print(f"[{_now_str()}] [{step_num}/{total_steps}] [{agent_name}] STARTING...")

        section = (
            "================================================================================\n"
            f"## [{step_num}/{total_steps}] {agent_name}\n"
            "================================================================================\n"
            f"- **Started At**: {_now_detail_str()}\n\n"
            "### Input\n"
            "```json\n"
            f"{_format_json(inputs)}\n"
            "```\n\n"
        )
        self._write(section)

    def log_paper_extraction(
        self,
        index: int,
        total: int,
        paper: Paper,
        claims: Sequence[SentenceUnit],
        duration: float,
    ) -> None:
        if self.console_output:
            short_title = paper.title if len(paper.title) <= 60 else paper.title[:57] + "..."
            print(f"[{_now_str()}]       - Abstract [{index}/{total}]: \"{short_title}\" -> {len(claims)} units ({duration:.2f}s)")

        paper_log = (
            f"#### Paper [{index}/{total}]: {paper.title} (ID: `{paper.id}`)\n"
            f"- **Source**: `{paper.source}` | **Year**: `{paper.year}` | **DOI/URL**: `{paper.doi or paper.url or 'N/A'}`\n"
            f"- **Duration**: {duration:.2f}s\n"
            "- **Abstract**:\n"
            f"> {paper.abstract}\n\n"
            f"- **Sentence Units ({len(claims)})**:\n"
            "```json\n"
            f"{_format_json(claims)}\n"
            "```\n\n"
        )
        self._write(paper_log)

    def progress_agent(self, agent_name: str, message: str) -> None:
        if self.console_output:
            print(f"[{_now_str()}]       - [{agent_name}] {message}")
        self._write(f"- **Progress**: {message}\n")

    def end_agent(
        self,
        agent_name: str,
        step_num: int,
        total_steps: int,
        outputs: Any,
        summary_msg: str = "",
    ) -> None:
        """Write the outputs, the duration and the token usage of an agent."""
        start = self.agent_start_times.get(agent_name, self.start_time)
        duration = time.time() - start

        if self.console_output:
            summary_part = f" -> {summary_msg}" if summary_msg else ""
            print(f"[{_now_str()}] [{step_num}/{total_steps}] [{agent_name}] COMPLETED ({duration:.2f}s){summary_part}")

        out_section = (
            "### Output\n"
            "```json\n"
            f"{_format_json(outputs)}\n"
            "```\n\n"
            f"- **Completed At**: {_now_detail_str()}\n"
            f"- **Duration**: {duration:.2f}s\n"
            f"- **LLM usage**: {_format_usage(llm_usage_since(self.usage_marks.get(agent_name, self.pipeline_mark)))}\n"
            "- **Status**: SUCCESS\n\n"
        )
        self._write(out_section)

    def log_warning(self, agent_name: str, message: str) -> None:
        if self.console_output:
            print(f"[{_now_str()}] ⚠️  [{agent_name}] Warning: {message}")

        self._write(f"> [!WARNING]\n> **{agent_name} Warning**: {message}\n\n")

    def log_error(self, agent_name: str, exc: Exception) -> None:
        if self.console_output:
            print(f"[{_now_str()}] ❌ [{agent_name}] ERROR: {exc}", file=sys.stderr)

        tb = traceback.format_exc()
        self._write(
            f"> [!CAUTION]\n"
            f"> **{agent_name} Error**: {exc}\n"
            ">\n"
            "> ```text\n"
            f"> {tb}\n"
            "> ```\n"
            "- **Status**: FAILED\n\n"
        )

    def end_pipeline(
        self,
        report: Optional[ResearchReport] = None,
        success: bool = True,
        error_msg: Optional[str] = None,
    ) -> None:
        """Close the log with the result or the error; a second call does nothing."""
        if self._is_closed:
            return

        total_duration = time.time() - self.start_time
        status_str = "COMPLETED" if success else "FAILED"

        if self.console_output:
            print(f"[{_now_str()}] >>> RESEARCH PIPELINE {status_str} (Total: {total_duration:.2f}s)")
            print(f"[{_now_str()}] Log saved to: {self.log_file_path}")

        summary_stats = ""
        if report:
            summary_stats = (
                f"- **Papers Retrieved**: {len(report.papers)}\n"
                f"- **Sentence Units**: {len(report.units)}\n"
                f"- **References Cited**: {len(report.references)}\n"
                f"- **Warnings Recorded**: {len(report.warnings)}\n"
            )

        footer = (
            "================================================================================\n"
            "## Pipeline Summary\n"
            "================================================================================\n"
            f"- **Finished At**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- **Total Duration**: {total_duration:.2f}s\n"
            f"- **LLM usage**: {_format_usage(llm_usage_since(self.pipeline_mark))}\n"
            f"- **Final Status**: {status_str}\n"
        )
        if error_msg:
            footer += f"- **Error Message**: {error_msg}\n"
        if summary_stats:
            footer += f"\n### Key Metrics\n{summary_stats}\n"

        self._write(footer)

        if self._file and not self._file.closed:
            self._file.close()
        self._is_closed = True
