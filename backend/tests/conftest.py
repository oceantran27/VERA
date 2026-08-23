"""
Shared fixtures and mock clients for VERA test suite.
"""

from typing import Any, Dict, List, Optional

import pytest

from vera.embeddings import EmbeddingClient
from vera.llm import LLMClient
from vera.schemas import PaperInputSchema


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
        return "Synthesized scientific prose [P1]."

    def generate_json(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> Dict[str, Any]:
        prompt_lower = prompt.lower()
        sys_lower = (system_prompt or "").lower()

        # 1. Query decomposition
        if (
            "decompose" in sys_lower
            or "academic sub-queries" in sys_lower
            or "research question:" in prompt_lower
        ):
            return {
                "sub_queries": [
                    "deep learning genomics protein folding",
                    "alphafold structure prediction accuracy",
                ],
                "rationale": "High precision decomposition",
            }

        # 2. Cluster schema generation
        if "taxonomy" in sys_lower or "representative papers" in prompt_lower:
            return {
                "cluster_label": "Deep Learning Protein Structure",
                "cluster_fields": [
                    "architecture",
                    "target_dataset",
                    "accuracy_metric",
                    "optimization",
                ],
            }

        # 3. Cluster extraction
        if "extractor" in sys_lower or "target cluster fields" in prompt_lower:
            return {
                "finding": "Achieved 92.4% accuracy on CASP14 targets",
                "metric_name": "accuracy",
                "metric_value": "92.4%",
                "dataset": "CASP14",
                "method": "Evoformer Attention",
                "dynamic_fields": [
                    {
                        "field_name": "architecture",
                        "field_value": "Evoformer",
                        "sentence_id": "S1",
                        "confidence": "HIGH",
                    },
                    {
                        "field_name": "accuracy_metric",
                        "field_value": "92.4%",
                        "sentence_id": "S2",
                        "confidence": "HIGH",
                    },
                ],
                "extraction_confidence": "HIGH",
            }

        # 4. Narrative synthesis
        if "synthesizer" in sys_lower or "section:" in prompt_lower:
            return {
                "section_title": "Deep Learning Protein Structure",
                "summary": "Recent deep learning models significantly improve protein structure prediction accuracy.",
                "sentences": [
                    {
                        "sentence_id": "S1",
                        "text": "AlphaFold achieves 92.4% accuracy on CASP14 targets [P1].",
                        "cited_paper_dois": ["10.1038/s41586-021-03819-2"],
                    },
                    {
                        "sentence_id": "S2",
                        "text": "ESM-2 scales language modeling to 15B parameters for zero-shot variant effect prediction [P2].",
                        "cited_paper_dois": ["10.1101/2022.07.20.500902"],
                    },
                ],
            }

        # 5. Claim decontextualization
        if "claim analyzer" in sys_lower or "narrative sentence:" in prompt_lower:
            return {
                "claims": [
                    {
                        "claim_id": "C1",
                        "text": "AlphaFold achieves 92.4% accuracy on CASP14 benchmark.",
                        "p_ids": ["P1"],
                    }
                ]
            }

        # 6. Entailment judge
        if "judge" in sys_lower or "factual claim to verify" in prompt_lower:
            return {
                "label": "SUPPORTED",
                "confidence": 0.95,
                "primary_sentence_id": "S1",
                "reasoning": "Evidence directly confirms the benchmark metric.",
            }

        # 7. Conflict detection
        if "conflict" in sys_lower or "contradiction" in sys_lower:
            return {
                "conflict_intensity": 0,
                "conflict_description": None,
            }

        # 8. Explanation builder
        if "explanation" in sys_lower:
            return {"explanation": "Claim is supported by benchmark results in CASP14."}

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
def sample_paper_inputs():
    return [
        PaperInputSchema(
            paper_doi="10.1038/s41586-021-03819-2",
            title="Highly accurate protein structure prediction with AlphaFold",
            abstract="Proteins are essential to life. Here we demonstrate AlphaFold, which predicts 3D coordinates with atomic accuracy.",
            published_date="2021-07-15",
            citation_count=12000,
            rank_position=1,
            relevance_score=0.95,
        ),
        PaperInputSchema(
            paper_doi="10.1101/2022.07.20.500902",
            title="Language models of protein sequences at scale",
            abstract="Large language models trained on evolutionary sequences learn atomic-level structural properties directly.",
            published_date="2022-07-20",
            citation_count=850,
            rank_position=2,
            relevance_score=0.88,
        ),
        PaperInputSchema(
            paper_doi="10.1126/science.abm4075",
            title="Accurate prediction of protein-protein interactions",
            abstract="RoseTTAFold enables simultaneous structure prediction for macromolecular complexes.",
            published_date="2022-08-05",
            citation_count=1400,
            rank_position=3,
            relevance_score=0.82,
        ),
    ]
