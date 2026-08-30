"""
WriterAgent for VERA.
Drafts citation-grounded academic Related Work reviews in Markdown with sequential
reference labels [R1], [R2] and a trailing references section.
"""

from __future__ import annotations

import json
import logging
from typing import List

import dspy

from vera.schemas import Paper, RelatedWorkDraft, ReportReference, SynthesisOutput

logger = logging.getLogger(__name__)


class WriterSignature(dspy.Signature):
    """Write an academic-style related work review in markdown with inline citation labels."""

    question = dspy.InputField(desc="The research question.")
    synthesis_json = dspy.InputField(
        desc="Cross-paper synthesis JSON with consensus, contradictions, and open gaps."
    )
    bibliography_json = dspy.InputField(
        desc="JSON list of papers with reference labels [R1], [R2], titles, authors, and years."
    )
    markdown = dspy.OutputField(
        desc="Markdown only. Use inline citation labels like [R1], [R2]. End with a '## References' section listing the labels."
    )


class WriterAgent(dspy.Module):
    """
    WriterAgent synthesizes the Related Work section using DSPy with citation grounding.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(WriterSignature)

    def forward(
        self,
        question: str,
        synthesis: SynthesisOutput,
        papers: List[Paper],
    ) -> RelatedWorkDraft:
        """
        Generate academic Related Work markdown draft.
        """
        bibliography = [
            {
                "label": f"R{idx}",
                "paper_id": paper.id,
                "doi": paper.doi,
                "title": paper.title,
                "year": paper.year,
                "source": paper.source,
                "url": paper.url,
            }
            for idx, paper in enumerate(papers, start=1)
        ]

        try:
            prediction = self.predictor(
                question=question,
                synthesis_json=json.dumps(synthesis.model_dump(mode="json"), indent=2),
                bibliography_json=json.dumps(bibliography, indent=2),
            )
            return RelatedWorkDraft(markdown=prediction.markdown.strip())
        except Exception as exc:
            logger.warning(f"WriterAgent prediction failed: {exc}")
            # Fallback basic draft
            ref_lines = "\n".join(
                [
                    f"- **[R{i}]** {p.title} ({p.year or 'N/A'}). DOI: {p.doi}"
                    for i, p in enumerate(papers, start=1)
                ]
            )
            fallback_md = f"# Related Work: {question}\n\n## Findings\n- Consensus: {'; '.join(synthesis.consensus)}\n\n## References\n{ref_lines}"
            return RelatedWorkDraft(markdown=fallback_md)


def build_report_references(papers: List[Paper]) -> List[ReportReference]:
    """
    Convert paper list to standardized report references with R1..Rn labels.
    """
    return [
        ReportReference(
            label=f"R{idx}",
            paper_id=paper.id,
            doi=paper.doi,
            title=paper.title,
            source=paper.source,
            year=paper.year,
            url=paper.url,
        )
        for idx, paper in enumerate(papers, start=1)
    ]
