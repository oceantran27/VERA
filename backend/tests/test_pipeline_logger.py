from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.models import (
    Claim,
    OpenGapCandidate,
    Paper,
    ResearchReport,
    RhetoricalType,
    SynthesisOutput,
)
from app.services.pipeline_logger import PipelineExecutionLogger


def _make_sample_report(report_id: str, question: str) -> ResearchReport:
    return ResearchReport(
        id=report_id,
        question=question,
        papers=[
            Paper(
                id="paper-1",
                title="Test Paper Title",
                abstract="This is a test abstract.",
                source="arxiv",
            )
        ],
        extractions=[
            Claim(
                paper_id="paper-1",
                text="Test Claim Text",
                rhetorical_type=RhetoricalType.RESULT,
            )
        ],
        synthesis=SynthesisOutput(
            open_gaps=[OpenGapCandidate(text="A test gap.")],
        ),
        related_work_markdown="## Related Work\n\nTest related work markdown draft.",
        warnings=["Test warning"],
        references=[],
    )


def test_pipeline_logger_full_lifecycle() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        report_id = "12345678-abcd-ef01-2345-6789abcdef01"
        question = "What is retrieval-augmented generation?"

        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=tmpdir,
            console_output=False,
        )

        logger.start_pipeline()
        logger.start_agent("SearchAgent", 1, 8, inputs={"question": question, "limit": 10})
        logger.log_warning("SearchAgent", "arXiv rate limit warning")
        logger.end_agent("SearchAgent", 1, 8, outputs={"total_papers": 1}, summary_msg="Collected 1 paper")

        paper = Paper(id="p1", title="Title A", abstract="Abstract A", source="arxiv")
        claim = Claim(paper_id="p1", text="Claim A", rhetorical_type=RhetoricalType.RESULT)
        logger.start_agent("ExtractionAgent", 2, 8, inputs={"papers_count": 1})
        logger.log_paper_extraction(1, 1, paper, [claim], 0.42)
        logger.end_agent("ExtractionAgent", 2, 8, outputs={"total_claims": 1})

        report = _make_sample_report(report_id, question)
        logger.end_pipeline(report=report, success=True)

        # Verify log file creation
        log_files = list(Path(tmpdir).glob("*.md"))
        assert len(log_files) == 1
        log_file = log_files[0]
        assert log_file.name.startswith("run_")
        assert "12345678" in log_file.name
        assert log_file.suffix == ".md"

        content = log_file.read_text(encoding="utf-8")
        assert "================================================================================" in content
        assert "## [1/8] SearchAgent" in content
        assert "## [2/8] ExtractionAgent" in content
        assert "### Input" in content
        assert "### Output" in content
        assert "arXiv rate limit warning" in content
        assert "Title A" in content
        assert "Claim A" in content
        assert "## Pipeline Summary" in content
        assert "COMPLETED" in content
        # No LLM call happened between the marks, so every agent and the pipeline report zero calls.
        assert content.count("- **LLM usage**: 0 calls, 0 prompt tokens, 0 completion tokens, cost 0.0000 USD") == 3


def test_pipeline_logger_error_capture() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        report_id = "87654321-fedc-ba98-7654-3210fedcba98"
        question = "How to handle errors in pipeline?"

        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=tmpdir,
            console_output=False,
        )

        logger.start_pipeline()
        logger.start_agent("SearchAgent", 1, 8, inputs={"question": question})

        try:
            raise RuntimeError("API key invalid or expired")
        except RuntimeError as exc:
            logger.log_error("SearchAgent", exc)
            logger.end_pipeline(success=False, error_msg=str(exc))

        log_files = list(Path(tmpdir).glob("*.md"))
        assert len(log_files) == 1
        content = log_files[0].read_text(encoding="utf-8")

        assert "SearchAgent Error" in content
        assert "API key invalid or expired" in content
        assert "RuntimeError" in content
        assert "FAILED" in content


def test_llm_usage_reads_dict_and_object_history_entries() -> None:
    # DSPy appends history entries shaped like these two; only the accessor is tested, not a pipeline input.
    from types import SimpleNamespace

    from dspy.clients.base_lm import GLOBAL_HISTORY

    from app.llm import llm_usage_mark, llm_usage_since

    mark = llm_usage_mark()
    GLOBAL_HISTORY.append({"usage": {"prompt_tokens": 10, "completion_tokens": 4}, "cost": 0.5})
    GLOBAL_HISTORY.append(SimpleNamespace(usage={"prompt_tokens": 1, "completion_tokens": 2}, cost=None))
    try:
        assert llm_usage_since(mark) == {"calls": 2, "prompt_tokens": 11, "completion_tokens": 6, "cost": 0.5}
    finally:
        del GLOBAL_HISTORY[mark:]
