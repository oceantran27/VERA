"""
ExtractionAgent for VERA.
Extracts structured scientific findings (claims, methods, datasets, results, limitations)
from paper abstracts using DSPy modules and robust JSON schema parsing.
"""

from __future__ import annotations

import logging
from typing import List

import dspy
from pydantic import BaseModel, Field

from vera.llm import parse_json_payload
from vera.schemas import Paper, PaperExtraction

logger = logging.getLogger(__name__)


class ExtractionSchema(BaseModel):
    claims: List[str] = Field(default_factory=list)
    methods: List[str] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    results: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class ExtractionSignature(dspy.Signature):
    """Extract structured findings from a scientific paper abstract. Return JSON only."""

    question = dspy.InputField(desc="The core research question or topic.")
    title = dspy.InputField(desc="The title of the academic paper.")
    abstract = dspy.InputField(desc="The abstract text of the academic paper.")
    extraction_json = dspy.OutputField(
        desc="JSON object with string arrays: claims, methods, datasets, results, limitations."
    )


class ExtractionAgent(dspy.Module):
    """
    ExtractionAgent processes individual paper abstracts into structured extractions
    via DSPy.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(ExtractionSignature)

    def forward(self, question: str, paper: Paper) -> PaperExtraction:
        """
        Extract structured findings from a paper abstract.
        """
        try:
            prediction = self.predictor(
                question=question,
                title=paper.title,
                abstract=paper.abstract or "",
            )
            parsed = parse_json_payload(prediction.extraction_json, ExtractionSchema)
            return PaperExtraction(
                paper_id=paper.id,
                doi=paper.doi,
                title=paper.title,
                claims=parsed.claims,
                methods=parsed.methods,
                datasets=parsed.datasets,
                results=parsed.results,
                limitations=parsed.limitations,
            )
        except Exception as exc:
            logger.warning(
                f"ExtractionAgent prediction failed for paper {paper.doi} ({paper.title}): {exc}"
            )
            # Fallback gracefully with paper title as claim
            return PaperExtraction(
                paper_id=paper.id,
                doi=paper.doi,
                title=paper.title,
                claims=[paper.title],
                methods=[],
                datasets=[],
                results=[],
                limitations=[],
            )
