from __future__ import annotations

import importlib.util
from pathlib import Path

from app.models import GENERAL_CONTEXT_SECTION, Outline, OutlineSection, PaperAssignment

_SPEC = importlib.util.spec_from_file_location(
    "p10_leakage_baseline", Path(__file__).resolve().parents[1] / "scripts" / "p10_leakage_baseline.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
paragraph_purity = _MODULE.paragraph_purity


def _outline() -> Outline:
    section = lambda name: OutlineSection(name=name, definition="d", criteria="c")
    return Outline(
        sections=[section("A"), section("B")],
        assignments=[
            PaperAssignment(paper_id="p1", primary_section="A"),
            PaperAssignment(paper_id="p2", primary_section="A"),
            PaperAssignment(paper_id="p3", primary_section="B"),
            PaperAssignment(paper_id="p4", primary_section="B"),
            PaperAssignment(paper_id="p5", primary_section=GENERAL_CONTEXT_SECTION),
        ],
    )


LABELS = {f"R{i}": f"p{i}" for i in range(1, 6)}


def test_pure_paragraphs_have_purity_one() -> None:
    markdown = "## A\n\nOne [R1]. Two [R2].\n\nThree [R3] and [R4].\n\n## References\n\n- [R1] x"
    result = paragraph_purity(markdown, _outline(), LABELS)

    assert result == {"paragraphs": 2, "citations": 4, "deviating_citations": 0, "purity": 1.0}


def test_mixed_paragraph_counts_the_minority_as_deviating() -> None:
    markdown = "A text [R1] [R2] and one from B [R3].\n\nOnly background [R5]."
    result = paragraph_purity(markdown, _outline(), LABELS)

    assert result["paragraphs"] == 2 and result["citations"] == 4
    assert result["deviating_citations"] == 1 and result["purity"] == 0.75


def test_paragraph_without_known_citations_is_skipped() -> None:
    result = paragraph_purity("No citations here.\n\nGhost [R9].", _outline(), LABELS)

    assert result["paragraphs"] == 0 and result["purity"] is None


def test_flat_draft_calls_the_writer_with_the_current_signature(monkeypatch) -> None:
    import contextlib

    from app.config import Settings
    from app.models import Paper, RelatedWorkDraft, ResearchReport, SynthesisOutput
    from app import config as config_module, llm as llm_module
    from app.services import pipeline as pipeline_module

    calls: list[dict] = []

    class RecordingWriter:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return RelatedWorkDraft(markdown="flat draft")

    monkeypatch.setattr(pipeline_module, "WriterAgent", RecordingWriter)
    monkeypatch.setattr(config_module, "get_settings", lambda: Settings(llm_api_key="test-key"))
    monkeypatch.setattr(llm_module, "dspy_context", lambda settings: contextlib.nullcontext())
    paper = Paper(id="p1", title="T", abstract="A.", source="arxiv", url="u", year=2020, authors=[])
    report = ResearchReport(question="q", papers=[paper], synthesis=SynthesisOutput(), related_work_markdown="x")

    assert _MODULE._flat_draft(report) == "flat draft"
    assert set(calls[0]) == {"question", "claims", "open_gaps", "papers"}
