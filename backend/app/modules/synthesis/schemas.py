from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field, model_validator




class AbstractSentence(BaseModel):
    """
    Indexed sentence from a paper's abstract.
    """
    sentence_id: int = Field(..., description="0-indexed sentence identifier within the abstract")
    text: str = Field(..., description="Sentence text content")


class PaperExtractionResult(BaseModel):
    """
    Individual metric/evaluation result extracted from a paper abstract.
    """
    metric_name: str = Field(..., description="Name of the metric (e.g. Accuracy, F1-Score, BLEU)")
    value: str = Field(..., description="Extracted result value as string (e.g. '92.3%', '0.89')")
    dataset: Optional[str] = Field(None, description="Dataset name associated with the metric if specified")
    condition: Optional[str] = Field(None, description="Evaluation condition or setting if specified (e.g. 'zero-shot', '5-fold CV')")
    sentence_id: int = Field(..., description="0-indexed sentence identifier in the abstract as provenance")


class PaperExtractionLLMOutput(BaseModel):
    """
    Structured output schema requested directly from LLM.
    Note: 'limitation' field is explicitly excluded per project spec.
    """
    method: Optional[str] = Field(None, description="Core methodology or algorithmic technique introduced/used")
    method_sentence_id: Optional[int] = Field(None, description="Sentence index in abstract where method is stated")
    approach_type: Optional[str] = Field(None, description="High-level category or paradigm (e.g. Transformer, Graph Neural Network)")
    approach_type_sentence_id: Optional[int] = Field(None, description="Sentence index in abstract where approach_type is stated")
    dataset: Optional[str] = Field(None, description="Primary dataset(s) benchmarked or evaluated")
    dataset_sentence_id: Optional[int] = Field(None, description="Sentence index in abstract where dataset is stated")
    metric: Optional[str] = Field(None, description="Primary evaluation metric(s) reported")
    metric_sentence_id: Optional[int] = Field(None, description="Sentence index in abstract where metric is stated")
    contribution: Optional[str] = Field(None, description="Main contribution or key finding summary")
    contribution_sentence_id: Optional[int] = Field(None, description="Sentence index in abstract where contribution is stated")
    results: List[PaperExtractionResult] = Field(default_factory=list, description="Array of extracted quantitative/qualitative metric results")

    @model_validator(mode="before")
    @classmethod
    def preprocess_nested_llm_dict(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values

        scalar_fields = ["method", "approach_type", "dataset", "metric", "contribution"]
        for field in scalar_fields:
            raw_val = values.get(field)
            if isinstance(raw_val, dict):
                # LLM returned nested object {"value": "...", "sentence_id": X}
                values[field] = raw_val.get("value")
                if values.get(f"{field}_sentence_id") is None:
                    values[f"{field}_sentence_id"] = raw_val.get("sentence_id")

        return values



class PaperExtraction(PaperExtractionLLMOutput):
    """
    Full paper extraction schema incorporating canonical paper metadata and confidence rating.
    """
    paper_doi: str = Field(..., description="Canonical paper DOI identifier")
    public_paper_ref: str = Field("P1", description="Short paper display reference for synthesis citations (e.g. P1, P2)")
    extraction_confidence: Literal["HIGH", "LOW"] = Field("HIGH", description="HIGH if fewer than 3 scalar fields are null, else LOW")


class PaperInputSchema(BaseModel):
    """
    Input paper metadata required for structured extraction.
    """
    paper_doi: str = Field(..., description="Canonical paper DOI")
    title: str = Field(..., description="Paper title")
    abstract: Optional[str] = Field(None, description="Paper abstract text (may be None/empty)")
    public_paper_ref: Optional[str] = Field(None, description="Optional display reference (e.g. P1)")


class StructuredExtractionRequest(BaseModel):
    """
    Request DTO for batch structured extraction.
    """
    papers: List[PaperInputSchema] = Field(..., description="List of paper metadata records from discovery run")


class StructuredExtractionResponse(BaseModel):
    """
    Response DTO for batch structured extraction.
    """
    extractions: List[PaperExtraction] = Field(default_factory=list, description="List of extracted paper attributes")
    excluded_papers: List[Dict[str, Any]] = Field(default_factory=list, description="List of papers skipped due to missing/empty abstract")
    warning_data: Optional[Dict[str, Any]] = Field(None, description="Summary warnings regarding extraction run")


class SynthesisRequest(BaseModel):
    """
    Synthesis request input containing discovery_run_id or list of papers.
    """
    discovery_run_id: Optional[str] = None
    paper_dois: Optional[List[str]] = None


class SynthesisResponse(BaseModel):
    """
    Synthesis response containing final comparison table and synthesized narrative.
    """
    extractions: List[PaperExtraction] = Field(default_factory=list)
    comparison_table: Dict[str, Any] = Field(default_factory=dict)
    narrative: str = Field("")

