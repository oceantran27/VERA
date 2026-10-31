from __future__ import annotations

import asyncio
import json

import pytest

from app.config import Settings
from app.evaluation import eval_compare, eval_runner
from app.evaluation.eval_models import (
    FullCitationEvaluationReport,
    StructuralIntegrityScores,
)
from app.models import Paper, ReportReference, ResearchReport, SynthesisOutput
from app.store import SQLiteReportStore


def _records(values: dict[str, dict]) -> dict[str, dict]:
    return {qid: {"question_id": qid, **metrics} for qid, metrics in values.items()}


def test_holm_adjusts_in_order_and_stays_monotone() -> None:
    adjusted = eval_compare.holm({"a": 0.01, "b": 0.04, "c": 0.03})

    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)  # never below the previous adjusted value


def test_wilcoxon_is_one_for_identical_pairs_and_small_for_a_consistent_gain() -> None:
    assert eval_compare.paired_wilcoxon([0.5, 0.6], [0.5, 0.6]) == 1.0
    assert eval_compare.paired_wilcoxon([], []) is None
    a = [0.40, 0.42, 0.50, 0.55, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65]
    b = [x + 0.05 + 0.01 * i for i, x in enumerate(a)]
    assert eval_compare.paired_wilcoxon(a, b) < 0.01


def _arms(gain: float, bc_drop: float = 0.0):
    ids = [f"Q{i:02d}" for i in range(1, 11)]
    base = {
        q: {
            "multi_paper_share": 0.1 + 0.01 * i,
            "bc": 0.6,
            "vcr": 1.0,
            "pcr": 0.0,
            "citation_density": 1.2,
            "words": 300,
            "cited_sentences": 10,
            "leakage_rate": None,
        }
        for i, q in enumerate(ids)
    }
    prop = {
        q: {
            **m,
            "multi_paper_share": m["multi_paper_share"] + gain + 0.002 * i,
            "bc": 0.6 - bc_drop,
            "leakage_rate": 0.05,
        }
        for i, (q, m) in enumerate(base.items())
    }
    return _records(base), _records(prop)


def test_compare_reports_a_significant_gain_and_a_passing_guardrail() -> None:
    a, b = _arms(gain=0.1)
    result = eval_compare.compare(a, b)

    assert result["primary_significant"] is True and result["guardrail_ok"] is True
    assert result["primary"]["delta"] > 0.1 and result["primary"]["n"] == 10
    assert result["descriptive"]["leakage_rate"]["mean_a"] is None  # the baseline has no sections
    assert result["descriptive"]["leakage_rate"]["mean_b"] == pytest.approx(0.05)
    assert "p_holm" in result["secondary"]["vcr"]


def test_compare_flags_a_guardrail_violation_and_a_negative_result() -> None:
    a, b = _arms(gain=-0.1, bc_drop=0.08)
    result = eval_compare.compare(a, b)

    assert result["guardrail_ok"] is False
    assert result["primary"]["delta"] < 0
    text = eval_compare.format_comparison(result, "base", "vera")
    assert "VIOLATED" in text and "proposed arm not higher" in text


def test_compare_pairs_by_question_id_and_lists_unmatched() -> None:
    a, b = _arms(gain=0.1)
    del b["Q10"]
    b["Q99"] = dict(b["Q01"], question_id="Q99")
    result = eval_compare.compare(a, b)

    assert result["primary"]["n"] == 9
    assert result["unmatched_a"] == ["Q10"] and result["unmatched_b"] == ["Q99"]


def test_report_metrics_count_cited_sentences_density_and_words() -> None:
    from app.evaluation.integrity_checker import evaluate_structural_integrity

    papers = [Paper(id=f"p{i}", title=f"T{i}", abstract="a", source="arxiv", url="u", year=2020, authors=[]) for i in (1, 2)]
    markdown = "## A\n\nFirst claim [R1]. Second claim [R1][R2]. Uncited sentence here.\n\n## References\n\n- [R1] T1\n- [R2] T2"
    report = ResearchReport(
        question="q", papers=papers, synthesis=SynthesisOutput(), related_work_markdown=markdown,
        references=[ReportReference(label=f"R{i}", paper_id=f"p{i}", title=f"T{i}", source="arxiv", year=2020, url="u") for i in (1, 2)],
        writer_diagnostics={"leakage_rate": 0.25},
    )
    _, parsed = evaluate_structural_integrity(report)
    metrics = eval_compare.report_metrics(report, parsed)

    assert metrics["cited_sentences"] == 2
    assert metrics["citation_density"] == pytest.approx(1.5)
    assert metrics["multi_paper_share"] == pytest.approx(0.5)
    assert metrics["leakage_rate"] == 0.25 and metrics["words"] > 8


def test_runner_runs_deterministic_structural_and_synthesis_evaluation(tmp_path) -> None:
    papers = [Paper(id="p1", title="T1", abstract="a", source="arxiv", url="u", year=2020, authors=[])]
    report = ResearchReport(
        id="r1", question="question 1?", papers=papers, synthesis=SynthesisOutput(),
        related_work_markdown="First claim [R1].\n\n## References\n\n- [R1] T1",
        references=[ReportReference(label="R1", paper_id="p1", title="T1", source="arxiv", year=2020, url="u")],
    )
    db = tmp_path / "bench_demo.db"
    SQLiteReportStore(str(db)).save(report)
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([{"id": "Q01", "domain": "cs", "topic": "t", "question": "question 1?"}]), encoding="utf-8")

    output = tmp_path / "results_demo.json"

    summary = asyncio.run(
        eval_runner.run_benchmark(
            db_path=str(db), output_file=str(output), questions_file=str(questions),
            log_dir=str(tmp_path / "logs"), arm="demo",
        )
    )

    record = summary["detailed_reports"][0]
    assert record["vcr"] == pytest.approx(1.0)
    assert record["bc"] == pytest.approx(1.0)
    assert record["pcr"] == pytest.approx(0.0)
    assert record["rsp"] is True
    assert record["cited_sentences"] == 1
    assert "citation_density" in record
    assert summary["arm"] == "demo"
    assert eval_compare.load_results(str(output))["Q01"]["vcr"] == pytest.approx(1.0)
