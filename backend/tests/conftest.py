"""
Shared fixtures and mock clients for VERA test suite.
"""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import dspy
import pytest

from vera.embeddings import EmbeddingClient
from vera.llm import LLMClient
from vera.schemas import (
    Paper,
    PaperExtraction,
    RelatedWorkDraft,
    ReportReference,
    ResearchReport,
    SearchResults,
    SynthesisOutput,
    ThematicCluster,
)


class MockLLMClient(LLMClient):
    """
    Mock LLM client for testing without external API calls.
    """

    def __init__(self, response_map: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.response_map = response_map or {}

    def generate(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> str:
        return "Synthesized scientific prose [R1]."

    def generate_json(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> Dict[str, Any]:
        prompt_lower = prompt.lower()
        sys_lower = (system_prompt or "").lower()

        # Query decomposition
        if (
            "decompose" in sys_lower
            or "academic" in sys_lower
            or "subqueries" in sys_lower
            or "research question:" in prompt_lower
        ):
            return {
                "subqueries": [
                    {
                        "id": "Q1",
                        "intent": "Deep learning architectures for protein structure prediction",
                        "search_query": "deep learning protein structure prediction alphafold",
                        "covers": ["Core Architecture", "Deep Learning"],
                    },
                    {
                        "id": "Q2",
                        "intent": "Accuracy evaluation and verification benchmarks in CASP",
                        "search_query": "protein structure prediction CASP benchmark accuracy",
                        "covers": ["Verification", "Benchmarks"],
                    },
                    {
                        "id": "Q3",
                        "intent": "Comparative performance across generative and evolutionary models",
                        "search_query": "generative protein sequence structure models comparison",
                        "covers": ["Comparative Studies", "Limitations"],
                    },
                ],
                "assumptions": ["Assumed focus on 3D coordinate prediction"],
                "ambiguities": ["Resolved ambiguous terms to CASP standards"],
            }

        return {}


class MockEmbeddingClient(EmbeddingClient):
    """
    Mock embedding client returning deterministic embeddings.
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim

    def get_embedding(self, text: str, is_query: bool = False) -> List[float]:
        if not text:
            return []
        val = (abs(hash(text)) % 100) / 100.0
        vec = [val + (i * 0.01) for i in range(self.dim)]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self.get_embedding(t) for t in texts]


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def mock_embeddings():
    return MockEmbeddingClient()


@pytest.fixture
def sample_papers():
    return [
        Paper(
            id="paper_1",
            doi="10.1038/s41586-021-03819-2",
            title="Highly accurate protein structure prediction with AlphaFold",
            abstract="Proteins are essential to life. Here we demonstrate AlphaFold, which predicts 3D coordinates with atomic accuracy.",
            source="semantic_scholar",
            published_date="2021-07-15",
            year=2021,
            authors=["John Jumper", "Demis Hassabis"],
            citation_count=12000,
            relevance_score=0.95,
            matched_query_ids=["Q1"],
        ),
        Paper(
            id="paper_2",
            doi="10.1101/2022.07.20.500902",
            title="Language models of protein sequences at scale",
            abstract="Large language models trained on evolutionary sequences learn atomic-level structural properties directly.",
            source="arxiv",
            published_date="2022-07-20",
            year=2022,
            authors=["Alexander Rives"],
            citation_count=850,
            relevance_score=0.88,
            matched_query_ids=["Q1", "Q2"],
        ),
        Paper(
            id="paper_3",
            doi="10.1126/science.abm4075",
            title="Accurate prediction of protein-protein interactions",
            abstract="RoseTTAFold enables simultaneous structure prediction for macromolecular complexes.",
            source="semantic_scholar",
            published_date="2022-08-05",
            year=2022,
            authors=["Minkyung Baek", "David Baker"],
            citation_count=1400,
            relevance_score=0.82,
            matched_query_ids=["Q2"],
        ),
    ]


@pytest.fixture
def sample_extractions(sample_papers):
    return [
        PaperExtraction(
            paper_id=p.id,
            doi=p.doi,
            title=p.title,
            claims=[f"Claim for {p.title}"],
            methods=["Deep Neural Network"],
            datasets=["CASP14"],
            results=["Achieved high accuracy"],
            limitations=["Requires high compute"],
        )
        for p in sample_papers
    ]


@pytest.fixture
def sample_synthesis(sample_papers):
    return SynthesisOutput(
        clusters=[
            ThematicCluster(
                cluster_id="cluster_1",
                cluster_label="Structural Biology & Deep Learning",
                paper_ids=[p.id for p in sample_papers],
            )
        ],
        consensus=[
            "Deep learning and attention mechanisms substantially improve 3D macromolecular structure prediction accuracy."
        ],
        contradictions=[],
        open_gaps=[
            "Predicting dynamics and conformational changes in intrinsically disordered proteins remains challenging."
        ],
    )
