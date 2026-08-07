"""
Unit tests for Step 4: Narrative Synthesizer component in Layer 2 Synthesis.
"""
from typing import Any, Type, TypeVar, List
import pytest
from pydantic import BaseModel

from app.infrastructure.llm.provider import BaseLLMProvider
from app.modules.synthesis.components.narrative_synthesizer import NarrativeSynthesizer
from app.modules.synthesis.schemas import (
    PaperExtraction,
    ComparisonTable,
    ClusterComparisonTable,
    ComparisonSubGroup,
    ComparisonTableEntry,
    NarrativeSynthesis,
)

T = TypeVar("T", bound=BaseModel)


class MockLLMProvider(BaseLLMProvider):
    """Mock LLM provider returning customizable prose text."""

    def __init__(self, response_text: str = "") -> None:
        self.response_text = response_text

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self.response_text

    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        raise NotImplementedError()


def test_narrative_synthesizer_success():
    llm_output = (
        "VERA presents a modular framework for claim verification [P1]. "
        "It achieves 88.5% F1-score on ClimateFEVER [P1, P2]."
    )
    synthesizer = NarrativeSynthesizer(llm_provider=MockLLMProvider(llm_output))

    extractions = [
        PaperExtraction(paper_doi="10.1234/p1", public_paper_ref="P1", method="Method 1"),
        PaperExtraction(paper_doi="10.1234/p2", public_paper_ref="P2", method="Method 2"),
    ]
    comparison_table = ComparisonTable(
        clusters=[
            ClusterComparisonTable(
                cluster_label="Modular approaches",
                sub_groups=[
                    ComparisonSubGroup(
                        metric_name="F1-score",
                        dataset="ClimateFEVER",
                        comparable=True,
                        entries=[
                            ComparisonTableEntry(
                                value="88.5%",
                                source_sentence_id=0,
                                source_paper_doi="10.1234/p1",
                                public_paper_ref="P1",
                            )
                        ],
                    )
                ],
            )
        ]
    )

    synthesis: NarrativeSynthesis = synthesizer.synthesize(extractions, comparison_table)

    assert len(synthesis.sentences) == 2
    assert len(synthesis.excluded_sentences) == 0
    assert len(synthesis.missing_papers) == 0
    assert synthesis.sentences[0].cited_paper_refs == ["P1"]
    assert synthesis.sentences[1].cited_paper_refs == ["P1", "P2"]


def test_narrative_synthesizer_check_a_missing_citation_dropped():
    llm_output = (
        "VERA presents a modular framework for claim verification [P1]. "
        "This is an uncited general statement without any citation marker."
    )
    synthesizer = NarrativeSynthesizer(llm_provider=MockLLMProvider(llm_output))

    extractions = [
        PaperExtraction(paper_doi="10.1234/p1", public_paper_ref="P1", method="Method 1")
    ]

    synthesis: NarrativeSynthesis = synthesizer.synthesize(extractions, ComparisonTable())

    assert len(synthesis.sentences) == 1
    assert len(synthesis.excluded_sentences) == 1
    assert synthesis.excluded_sentences[0]["reason"] == "MISSING_CITATION_MARKER"


def test_narrative_synthesizer_check_b_unresolved_citation_dropped():
    llm_output = (
        "VERA presents a modular framework for claim verification [P1]. "
        "A non-existent study achieves high accuracy [P99]."
    )
    synthesizer = NarrativeSynthesizer(llm_provider=MockLLMProvider(llm_output))

    extractions = [
        PaperExtraction(paper_doi="10.1234/p1", public_paper_ref="P1", method="Method 1")
    ]

    synthesis: NarrativeSynthesis = synthesizer.synthesize(extractions, ComparisonTable())

    assert len(synthesis.sentences) == 1
    assert len(synthesis.excluded_sentences) == 1
    assert synthesis.excluded_sentences[0]["reason"] == "UNRESOLVED_CITATION_MARKER"


def test_narrative_synthesizer_missing_papers_coverage():
    llm_output = "VERA presents a modular framework for claim verification [P1]."
    synthesizer = NarrativeSynthesizer(llm_provider=MockLLMProvider(llm_output))

    extractions = [
        PaperExtraction(paper_doi="10.1234/p1", public_paper_ref="P1", method="Method 1"),
        PaperExtraction(paper_doi="10.1234/p2", public_paper_ref="P2", method="Method 2"),
    ]

    synthesis: NarrativeSynthesis = synthesizer.synthesize(extractions, ComparisonTable())

    assert len(synthesis.sentences) == 1
    assert synthesis.missing_papers == ["P2"]
