"""
Unit tests for ExtractionAgent.
"""

from unittest.mock import MagicMock

import dspy
import pytest

from vera.agents.extraction_agent import ExtractionAgent
from vera.schemas import Paper


def test_extraction_agent_forward_success(sample_papers):
    agent = ExtractionAgent()
    paper = sample_papers[0]

    mock_prediction = dspy.Prediction(
        extraction_json="""{
            "claims": ["AlphaFold achieves atomic accuracy on CASP14 targets"],
            "methods": ["Evoformer Attention", "Structure Module"],
            "datasets": ["CASP14", "PDB"],
            "results": ["92.4 GDT score"],
            "limitations": ["Requires high compute"]
        }"""
    )
    agent.predictor = MagicMock(return_value=mock_prediction)

    extraction = agent(question="Protein structure prediction", paper=paper)
    assert extraction.paper_id == paper.id
    assert extraction.doi == paper.doi
    assert len(extraction.claims) == 1
    assert "CASP14" in extraction.claims[0]
    assert "Evoformer Attention" in extraction.methods
    assert "PDB" in extraction.datasets


def test_extraction_agent_fallback_on_error(sample_papers):
    agent = ExtractionAgent()
    paper = sample_papers[0]

    agent.predictor = MagicMock(side_effect=RuntimeError("Model timeout"))

    extraction = agent(question="Protein structure prediction", paper=paper)
    assert extraction.paper_id == paper.id
    assert extraction.doi == paper.doi
    assert extraction.claims == [paper.title]
    assert extraction.methods == []
