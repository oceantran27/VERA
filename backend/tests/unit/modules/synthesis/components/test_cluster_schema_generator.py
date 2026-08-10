"""
Unit tests for Phase B: Cluster Schema Generator component in Layer 2 Synthesis.
"""
from typing import Any, Type, TypeVar
from pydantic import BaseModel

from app.infrastructure.llm.provider import BaseLLMProvider
from app.modules.synthesis.components.cluster_schema_generator import ClusterSchemaGenerator
from app.modules.synthesis.schemas import (
    ClusterConditionedSchema,
    PaperInputSchema,
)

T = TypeVar("T", bound=BaseModel)


class MockLLMProviderForSchema(BaseLLMProvider):
    """Mock LLM provider returning structured output for cluster schema generation."""

    def __init__(self, label: str = "Transformer Fine-Tuning", fields: list[str] = None) -> None:
        self.label = label
        self.fields = fields or ["method", "dataset", "metric", "contribution"]

    def complete(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, **kwargs: Any) -> str:
        return self.label

    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        if response_schema == ClusterConditionedSchema:
            return ClusterConditionedSchema(
                cluster_label=self.label,
                cluster_fields=self.fields,
            )  # type: ignore
        raise NotImplementedError()


def test_generate_cluster_schema_success():
    generator = ClusterSchemaGenerator(
        llm_provider=MockLLMProviderForSchema(
            label="Empirical Evaluation",
            fields=["method", "dataset", "accuracy", "contribution"],
        )
    )

    rep_papers = [
        PaperInputSchema(
            paper_doi="10.1234/p1",
            title="Transformer Model for Sentiment",
            abstract="We propose a Transformer model tested on SST-2 dataset.",
            public_paper_ref="P1",
        )
    ]

    schema_res = generator.generate_cluster_schema(rep_papers)

    assert schema_res.cluster_label == "Empirical Evaluation"
    assert "method" in schema_res.cluster_fields
    assert "accuracy" in schema_res.cluster_fields


def test_generate_cluster_schema_empty_papers_fallback():
    generator = ClusterSchemaGenerator(llm_provider=MockLLMProviderForSchema())
    schema_res = generator.generate_cluster_schema([])

    assert schema_res.cluster_label == "Ungrouped"
    assert "method" in schema_res.cluster_fields
