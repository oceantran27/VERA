"""
Unit tests for Phase B: Structured Extractor component in Layer 2 Synthesis.
"""
from typing import Any, Type, TypeVar
import pytest
from pydantic import BaseModel

from app.infrastructure.llm.provider import BaseLLMProvider
from app.modules.synthesis.components.structured_extractor import (
    StructuredExtractor,
    tokenize_abstract,
)
from app.modules.synthesis.exceptions import ExtractionProvenanceError, ExtractionError
from app.modules.synthesis.schemas import (
    PaperExtractionLLMOutput,
    PaperExtractionResult,
    PaperInputSchema,
)

T = TypeVar("T", bound=BaseModel)


class MockLLMProvider(BaseLLMProvider):
    """Mock LLM provider returning pre-configured Pydantic outputs."""

    def __init__(self, mock_output: BaseModel) -> None:
        self.mock_output = mock_output
        self.last_prompt = ""
        self.last_system_prompt = ""

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return ""

    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt or ""
        return self.mock_output  # type: ignore[return-value]


class FailingLLMProvider(BaseLLMProvider):
    """Mock LLM provider that raises exception."""

    def complete(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0, **kwargs: Any) -> str:
        raise RuntimeError("LLM Service Unavailable")

    def generate_structured_output(self, prompt: str, response_schema: Type[T], system_prompt: str | None = None, temperature: float = 0.0, **kwargs: Any) -> T:
        raise RuntimeError("LLM Service Unavailable")


def test_tokenize_abstract():
    abstract = "We propose VERA, a novel architecture. It achieves 95% accuracy on task X. Further work is needed."
    sentences = tokenize_abstract(abstract)
    assert len(sentences) == 3
    assert sentences[0].sentence_id == 0
    assert sentences[0].text == "We propose VERA, a novel architecture."
    assert sentences[1].sentence_id == 1
    assert sentences[1].text == "It achieves 95% accuracy on task X."
    assert sentences[2].sentence_id == 2
    assert sentences[2].text == "Further work is needed."

    assert tokenize_abstract("") == []
    assert tokenize_abstract(None) == []


def test_extract_paper_high_confidence():
    mock_output = PaperExtractionLLMOutput(
        method="VERA Neural Pipeline",
        method_sentence_id=0,
        approach_type="Transformer",
        approach_type_sentence_id=0,
        dataset="Benchmark-A",
        dataset_sentence_id=1,
        metric="Accuracy",
        metric_sentence_id=1,
        contribution="Improves accuracy by 5%",
        contribution_sentence_id=2,
        results=[
            PaperExtractionResult(
                metric_name="Accuracy",
                value="95%",
                dataset="Benchmark-A",
                condition="zero-shot",
                sentence_id=1,
            )
        ],
    )
    provider = MockLLMProvider(mock_output)
    extractor = StructuredExtractor(llm_provider=provider)

    abstract = "We propose VERA Neural Pipeline, a Transformer model. It evaluates on Benchmark-A with Accuracy metric. It improves accuracy by 5%."
    result = extractor.extract_paper(
        paper_doi="10.1234/test.001",
        title="VERA Paper",
        abstract=abstract,
        public_paper_ref="P1",
    )

    assert result.paper_doi == "10.1234/test.001"
    assert result.public_paper_ref == "P1"
    assert result.method == "VERA Neural Pipeline"
    assert result.method_sentence_id == 0
    assert result.approach_type == "Transformer"
    assert result.extraction_confidence == "HIGH"
    assert len(result.results) == 1
    assert result.results[0].value == "95%"


def test_extract_paper_low_confidence():
    # Only 1 non-null scalar field -> 4 null scalar fields (>= 3) -> LOW confidence
    mock_output = PaperExtractionLLMOutput(
        method="VERA Neural Pipeline",
        method_sentence_id=0,
        approach_type=None,
        approach_type_sentence_id=None,
        dataset=None,
        dataset_sentence_id=None,
        metric=None,
        metric_sentence_id=None,
        contribution=None,
        contribution_sentence_id=None,
        results=[],
    )
    provider = MockLLMProvider(mock_output)
    extractor = StructuredExtractor(llm_provider=provider)

    abstract = "We propose VERA Neural Pipeline. Simple study."
    result = extractor.extract_paper(
        paper_doi="10.1234/test.002",
        title="VERA Short Paper",
        abstract=abstract,
        public_paper_ref="P2",
    )

    assert result.extraction_confidence == "LOW"
    assert result.method == "VERA Neural Pipeline"
    assert result.dataset is None


def test_extract_paper_provenance_error():
    # Non-null method field without method_sentence_id -> ExtractionProvenanceError
    mock_output = PaperExtractionLLMOutput(
        method="VERA Neural Pipeline",
        method_sentence_id=None,  # Missing provenance!
        approach_type=None,
        approach_type_sentence_id=None,
        dataset=None,
        dataset_sentence_id=None,
        metric=None,
        metric_sentence_id=None,
        contribution=None,
        contribution_sentence_id=None,
        results=[],
    )
    provider = MockLLMProvider(mock_output)
    extractor = StructuredExtractor(llm_provider=provider)

    abstract = "We propose VERA Neural Pipeline."
    with pytest.raises(ExtractionProvenanceError) as exc_info:
        extractor.extract_paper(
            paper_doi="10.1234/test.003",
            title="VERA Invalid Provenance Paper",
            abstract=abstract,
        )

    assert "lacks required sentence_id provenance" in str(exc_info.value)


def test_extract_paper_out_of_bounds_sentence_id():
    # sentence_id 99 is out of bounds for 2-sentence abstract
    mock_output = PaperExtractionLLMOutput(
        method="VERA Neural Pipeline",
        method_sentence_id=99,  # Out of bounds!
        approach_type=None,
        approach_type_sentence_id=None,
        dataset=None,
        dataset_sentence_id=None,
        metric=None,
        metric_sentence_id=None,
        contribution=None,
        contribution_sentence_id=None,
        results=[],
    )
    provider = MockLLMProvider(mock_output)
    extractor = StructuredExtractor(llm_provider=provider)

    abstract = "We propose VERA Neural Pipeline. Simple study."
    result = extractor.extract_paper(
        paper_doi="10.1234/test.004",
        title="VERA Out of Bounds Paper",
        abstract=abstract,
    )

    # Should reset method and method_sentence_id to None instead of crashing
    assert result.method is None
    assert result.method_sentence_id is None
    assert result.extraction_confidence == "LOW"


def test_extract_paper_null_abstract():
    provider = MockLLMProvider(PaperExtractionLLMOutput())
    extractor = StructuredExtractor(llm_provider=provider)

    result = extractor.extract_paper(
        paper_doi="10.1234/test.005",
        title="No Abstract Paper",
        abstract=None,
        public_paper_ref="P5",
    )

    assert result.paper_doi == "10.1234/test.005"
    assert result.public_paper_ref == "P5"
    assert result.extraction_confidence == "LOW"
    assert result.method is None


def test_extract_batch():
    mock_output = PaperExtractionLLMOutput(
        method="Method X",
        method_sentence_id=0,
    )
    provider = MockLLMProvider(mock_output)
    extractor = StructuredExtractor(llm_provider=provider)

    papers = [
        PaperInputSchema(
            paper_doi="10.1234/valid.001",
            title="Valid Paper",
            abstract="Method X is used here.",
            public_paper_ref="P1",
        ),
        PaperInputSchema(
            paper_doi="10.1234/missing.002",
            title="Missing Abstract Paper",
            abstract="",
            public_paper_ref="P2",
        ),
    ]

    response = extractor.extract_batch(papers)

    assert len(response.extractions) == 2
    assert len(response.excluded_papers) == 1
    assert response.excluded_papers[0]["paper_doi"] == "10.1234/missing.002"
    assert response.warning_data is not None
    assert response.warning_data["excluded_paper_count"] == 1


def test_llm_failure_raises_extraction_error():
    provider = FailingLLMProvider()
    extractor = StructuredExtractor(llm_provider=provider)

    with pytest.raises(ExtractionError):
        extractor.extract_paper(
            paper_doi="10.1234/fail.001",
            title="Failing Paper",
            abstract="Some abstract content.",
        )


def test_preprocess_nested_llm_dict_handles_null_results():
    raw_dict = {
        "method": "Test Method",
        "method_sentence_id": 0,
        "results": [
            {"metric_name": "Accuracy", "value": None, "sentence_id": None},
            {"metric_name": None, "value": "90%", "sentence_id": 1},
            {"metric_name": None, "value": None, "sentence_id": None},
        ],
    }
    model = PaperExtractionLLMOutput.model_validate(raw_dict)
    assert len(model.results) == 2
    assert model.results[0].value == "N/A"
    assert model.results[0].sentence_id == 0
    assert model.results[1].metric_name == "Reported Result"
    assert model.results[1].value == "90%"

