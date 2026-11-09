from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from app.models import Outline, OutlineSection

_SPEC = importlib.util.spec_from_file_location(
    "p10_leakage_baseline", Path(__file__).resolve().parents[1] / "scripts" / "p10_leakage_baseline.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
paragraph_purity = _MODULE.paragraph_purity


def _outline(shared: tuple[str, ...] = ()) -> Outline:
    """Sections A (p1, p2) and B (p3, p4); p5 is in no section. Papers in `shared` are also members of B."""
    section = lambda name, ids: OutlineSection(name=name, definition="d", paper_ids=ids)
    return Outline(
        sections=[section("A", ["p1", "p2"]), section("B", [*shared, "p3", "p4"])],
    )


LABELS = {f"R{i}": f"p{i}" for i in range(1, 6)}


def test_pure_paragraphs_have_purity_one() -> None:
    markdown = "## A\n\nOne [R1]. Two [R2].\n\nThree [R3] and [R4].\n\n## References\n\n- [R1] x"
    result = paragraph_purity(markdown, _outline(), LABELS)

    assert result == {"paragraphs": 2, "citations": 4, "deviating_citations": 0, "purity": 1.0}


def test_mixed_paragraph_counts_the_minority_as_deviating() -> None:
    markdown = "A text [R1] [R2] and one from B [R3].\n\nOnly background [R5]."
    result = paragraph_purity(markdown, _outline(), LABELS)

    # [R5] is in no section: its paragraph has no citation to judge and is skipped
    assert result["paragraphs"] == 1 and result["citations"] == 3
    assert result["deviating_citations"] == 1 and result["purity"] == pytest.approx(2 / 3)


def test_a_paper_in_two_sections_deviates_from_neither() -> None:
    result = paragraph_purity("Shared [R1] with [R3] and [R4].", _outline(shared=("p1",)), LABELS)

    assert result == {"paragraphs": 1, "citations": 3, "deviating_citations": 0, "purity": 1.0}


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
