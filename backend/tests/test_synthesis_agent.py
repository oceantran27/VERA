"""
Unit tests for SynthesisAgent (thematic clustering and cross-paper synthesis).
"""

from unittest.mock import MagicMock

import dspy
import pytest

from vera.agents.synthesis_agent import SynthesisAgent, cluster_papers_thematic


def test_cluster_papers_thematic(sample_papers, mock_embeddings):
    clusters = cluster_papers_thematic(sample_papers, embedding_client=mock_embeddings)
    assert len(clusters) >= 1
    assert clusters[0].cluster_id.startswith("cluster_")
    total_assigned = sum(len(c.paper_ids) for c in clusters)
    assert total_assigned >= len(sample_papers)


def test_synthesis_agent_forward(sample_papers, sample_extractions, mock_embeddings):
    agent = SynthesisAgent(embedding_client=mock_embeddings)

    mock_prediction = dspy.Prediction(
        synthesis_json="""{
            "consensus": ["Deep learning accurately predicts 3D structure from sequence."],
            "contradictions": [],
            "open_gaps": ["Dynamic conformation predictions remain open."]
        }"""
    )
    agent.predictor = MagicMock(return_value=mock_prediction)

    output = agent(
        question="How does AI improve structural biology?",
        extractions=sample_extractions,
        papers=sample_papers,
    )

    assert len(output.clusters) >= 1
    assert len(output.consensus) == 1
    assert "accurately predicts 3D structure" in output.consensus[0]
    assert len(output.open_gaps) == 1
