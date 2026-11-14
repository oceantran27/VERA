"""OARelatedWork sample preparation and the given-papers search. Real rows of the downloaded test split only
(`data/oarw/`, not in git); the tests are skipped when the file is absent."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import oarw_prepare as oarw  # noqa: E402
import run_benchmark_pipeline as runner  # noqa: E402
from app.evaluation.integrity_checker import evaluate_structural_integrity  # noqa: E402
from app.models import ResearchReport, SynthesisOutput  # noqa: E402

PARQUET = BACKEND / oarw.DEFAULT_PARQUET
pytestmark = pytest.mark.skipif(not PARQUET.exists(), reason="OARelatedWork test split not downloaded")


def _rows(count: int) -> list[dict]:
    import pyarrow.parquet as pq

    columns = ["id", "title", "abstract", "related_work", "referenced", "bibliography", "fields_of_study", "year"]
    table = pq.ParquetFile(PARQUET).read_row_group(0, columns=columns)
    rows = [r for r in table.to_pylist() if oarw.MIN_REFERENCED <= len(r["referenced"]) <= oarw.MAX_REFERENCED]
    return rows[:count]


def test_cited_papers_carry_their_abstract_and_a_citable_label() -> None:
    row = _rows(1)[0]
    papers = [oarw.to_paper(document) for document in row["referenced"]]

    assert len(papers) == len(row["referenced"])
    assert all(p.abstract.strip() and p.source == "oarelatedwork" and p.id.startswith("oarw:") for p in papers)


def test_human_text_uses_only_labels_of_the_cited_papers_and_passes_the_structural_checks() -> None:
    for row in _rows(5):
        papers = [oarw.to_paper(document) for document in row["referenced"]]
        markdown, references = oarw.human_markdown(row, papers)
        report = ResearchReport(question="q", papers=papers, synthesis=SynthesisOutput(open_gaps=[]), related_work_markdown=markdown, references=references)

        scores, parsed = evaluate_structural_integrity(report)

        assert scores.valid_citation_ratio == 1.0
        assert scores.reference_section_parity
        assert parsed.unique_body_citations, "the human Related Work cites at least one paper"


def test_given_papers_search_returns_the_papers_of_the_question_and_respects_the_limit(tmp_path) -> None:
    row = _rows(1)[0]
    papers = [oarw.to_paper(document) for document in row["referenced"]]
    papers_file = tmp_path / "papers.json"
    papers_file.write_text(json.dumps({"the question": [p.model_dump() for p in papers]}), encoding="utf-8")

    search = runner.GivenPapersSearch(str(papers_file))
    results = asyncio.run(search.run("the question", limit=5))

    assert [p.id for p in results.papers] == [p.id for p in papers[:5]]


def test_exclude_questions_keeps_the_test_sample_disjoint_from_dev(tmp_path) -> None:
    import subprocess

    dev_dir, test_dir = tmp_path / "dev", tmp_path / "test"
    run = lambda *args: subprocess.run([sys.executable, str(BACKEND / "scripts" / "oarw_prepare.py"), *args], cwd=BACKEND, check=True, capture_output=True, text=True)  # noqa: E731
    run("--n", "10", "--seed", "1", "--out-dir", str(dev_dir))
    run("--n", "20", "--seed", "1", "--exclude-questions", str(dev_dir / "questions.json"), "--out-dir", str(test_dir))
    dev = {q["oarw_id"] for q in json.loads((dev_dir / "questions.json").read_text(encoding="utf-8"))}
    test = {q["oarw_id"] for q in json.loads((test_dir / "questions.json").read_text(encoding="utf-8"))}

    assert len(dev) == 10 and len(test) == 20
    assert not dev & test


def test_include_extends_an_earlier_sample_and_keeps_its_targets_and_reports(tmp_path) -> None:
    import subprocess

    from app.store import SQLiteReportStore

    base_dir, bigger_dir = tmp_path / "base", tmp_path / "bigger"
    run = lambda *args: subprocess.run([sys.executable, str(BACKEND / "scripts" / "oarw_prepare.py"), *args], cwd=BACKEND, check=True, capture_output=True, text=True)  # noqa: E731
    run("--n", "5", "--seed", "1", "--out-dir", str(base_dir))
    run("--n", "7", "--seed", "42", "--include", str(base_dir), "--out-dir", str(bigger_dir))
    base = json.loads((base_dir / "questions.json").read_text(encoding="utf-8"))
    bigger = json.loads((bigger_dir / "questions.json").read_text(encoding="utf-8"))
    papers = json.loads((bigger_dir / "papers.json").read_text(encoding="utf-8"))

    assert bigger[:5] == base and len(bigger) == 12
    assert [q["id"] for q in bigger] == [f"O{index:02d}" for index in range(1, 13)]
    assert len({q["oarw_id"] for q in bigger}) == 12  # the new targets are drawn outside the kept ones
    assert all(q["question"] in papers for q in bigger)
    store = SQLiteReportStore(str(bigger_dir / "human.db"))
    assert {summary.question for summary in store.list_reports(100)} == {q["question"] for q in bigger}
