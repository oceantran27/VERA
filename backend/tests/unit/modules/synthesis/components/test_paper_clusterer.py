"""
Unit tests for Phase A: Paper Clusterer (Raw-Abstract Clusterer) component in Layer 2 Synthesis.
"""
from typing import Any, Type, TypeVar, List

import numpy as np
import pytest
from pydantic import BaseModel

from app.infrastructure.llm.provider import BaseLLMProvider
from app.modules.discovery.components.embedding_provider import BaseEmbeddingProvider
from app.modules.synthesis.components.paper_clusterer import PaperClusterer
from app.modules.synthesis.schemas import (
    PaperExtraction,
    PaperInputSchema,
    ExtractionCluster,
)

T = TypeVar("T", bound=BaseModel)


class MockLLMProvider(BaseLLMProvider):
    """Mock LLM provider returning fixed string completion for cluster labeling."""

    def __init__(self, label: str = "Transformer-based approaches") -> None:
        self.label = label

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self.label

    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        raise NotImplementedError()


class DummyEmbeddingProvider(BaseEmbeddingProvider):
    """Dummy embedding provider generating predictable synthetic vectors for testing."""

    @property
    def model_name(self) -> str:
        return "dummy-test-model"

    def encode_query(self, query_text: str) -> np.ndarray:
        return np.ones(384, dtype=np.float32)

    def encode_passages(self, passage_texts: List[str]) -> np.ndarray:
        vectors = []
        for text in passage_texts:
            v = np.zeros(384, dtype=np.float32)
            if "transformer" in text.lower():
                v[0:10] = 1.0  # Cluster A
            elif "graph" in text.lower():
                v[10:20] = 1.0  # Cluster B
            else:
                v[20:30] = 1.0
            # Normalize vector
            norm = np.linalg.norm(v)
            v = v / (norm if norm != 0 else 1.0)
            vectors.append(v)
        return np.array(vectors)


def test_cluster_short_circuit_fewer_than_3_papers():
    clusterer = PaperClusterer(
        llm_provider=MockLLMProvider("Short Circuit Cluster"),
        embedding_provider=DummyEmbeddingProvider(),
    )
    raw_papers = [
        PaperInputSchema(
            paper_doi="10.1234/p1",
            title="Transformer Paper",
            abstract="We propose a novel transformer model for NLP.",
            public_paper_ref="P1",
        ),
        PaperInputSchema(
            paper_doi="10.1234/p2",
            title="Graph Paper",
            abstract="Graph neural networks for node classification.",
            public_paper_ref="P2",
        ),
    ]

    clusters = clusterer.cluster(raw_papers=raw_papers)
    assert len(clusters) == 1
    assert clusters[0].cluster_label == "Ungrouped"
    assert len(clusters[0].members) == 2


def test_cluster_grouping_and_phase_a_raw_papers():
    clusterer = PaperClusterer(
        llm_provider=MockLLMProvider("Transformer Synthesis"),
        embedding_provider=DummyEmbeddingProvider(),
    )

    raw_papers = [
        PaperInputSchema(
            paper_doi="10.1234/p1",
            title="Attention Transformer Model",
            abstract="Attention mechanism with Transformer architecture for machine translation.",
            public_paper_ref="P1",
            citation_count=100,
            published_date="2024",
            rank_position=1,
        ),
        PaperInputSchema(
            paper_doi="10.1234/p2",
            title="Self-Attention Transformer",
            abstract="Efficient Transformer model using sparse self-attention.",
            public_paper_ref="P2",
            citation_count=50,
            published_date="2023",
            rank_position=2,
        ),
        PaperInputSchema(
            paper_doi="10.1234/p3",
            title="Graph Convolutional Network",
            abstract="Deep learning on graph structured data using Graph neural network.",
            public_paper_ref="P3",
            citation_count=10,
            published_date="2022",
            rank_position=3,
        ),
        PaperInputSchema(
            paper_doi="10.1234/p4",
            title="Theory and Survey of Graph Learning",  # Theory/survey paper without extraction
            abstract="A comprehensive survey on Graph neural networks and representation learning.",
            public_paper_ref="P4",
            citation_count=5,
            published_date="2021",
            rank_position=4,
        ),
    ]

    clusters = clusterer.cluster(raw_papers=raw_papers)
    assert len(clusters) >= 1
    # Check members are assigned properly, including P4 (survey paper)
    dois_in_clusters = [m.paper_doi for c in clusters for m in c.members]
    assert "10.1234/p1" in dois_in_clusters
    assert "10.1234/p3" in dois_in_clusters
    assert "10.1234/p4" in dois_in_clusters


def test_select_representative_papers():
    clusterer = PaperClusterer(
        llm_provider=MockLLMProvider(),
        embedding_provider=DummyEmbeddingProvider(),
    )
    raw_papers = [
        PaperInputSchema(paper_doi="10.1234/p1", title="T1", citation_count=10, published_date="2020", rank_position=5),
        PaperInputSchema(paper_doi="10.1234/p2", title="T2", citation_count=100, published_date="2024", rank_position=1),
        PaperInputSchema(paper_doi="10.1234/p3", title="T3", citation_count=50, published_date="2023", rank_position=2),
        PaperInputSchema(paper_doi="10.1234/p4", title="T4", citation_count=50, published_date="2023", rank_position=3),
        PaperInputSchema(paper_doi="10.1234/p5", title="T5", citation_count=5, published_date="2021", rank_position=4),
        PaperInputSchema(paper_doi="10.1234/p6", title="T6", citation_count=0, published_date="2019", rank_position=6),
    ]

    representatives = clusterer._select_representative_papers(raw_papers, top_k=5)

    assert len(representatives) == 5
    # P2 (2024, 100 citations) should be top representative
    assert representatives[0].paper_doi == "10.1234/p2"

