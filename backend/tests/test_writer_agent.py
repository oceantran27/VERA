"""
Unit tests for WriterAgent (bibliography mapping and academic markdown drafting).
"""

from unittest.mock import MagicMock

import dspy
import pytest

from vera.agents.writer_agent import WriterAgent, build_report_references


def test_build_report_references(sample_papers):
    refs = build_report_references(sample_papers)
    assert len(refs) == len(sample_papers)
    assert refs[0].label == "R1"
    assert refs[0].paper_id == sample_papers[0].id
    assert refs[1].label == "R2"


def test_writer_agent_forward(sample_papers, sample_synthesis):
    agent = WriterAgent()

    mock_prediction = dspy.Prediction(
        markdown="""# Related Work: Protein Structure Prediction

Deep learning has revolutionized structural biology [R1]. Subsequent works scaled sequence models to billions of parameters [R2].

## References
- **[R1]** AlphaFold (2021)
- **[R2]** ESM-2 (2022)
"""
    )
    agent.predictor = MagicMock(return_value=mock_prediction)

    draft = agent(
        question="Protein Structure Prediction",
        synthesis=sample_synthesis,
        papers=sample_papers,
    )

    assert "[R1]" in draft.markdown
    assert "## References" in draft.markdown
