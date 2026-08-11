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
    metric_name: Optional[str] = Field("Reported Result", description="Name of the metric (e.g. Accuracy, F1-Score, BLEU)")
    value: Optional[str] = Field("N/A", description="Extracted result value as string (e.g. '92.3%', '0.89')")
    dataset: Optional[str] = Field(None, description="Dataset name associated with the metric if specified")
    condition: Optional[str] = Field(None, description="Evaluation condition or setting if specified (e.g. 'zero-shot', '5-fold CV')")
    sentence_id: Optional[int] = Field(0, description="0-indexed sentence identifier in the abstract as provenance")

    @model_validator(mode="before")
    @classmethod
    def default_none_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if data.get("value") is None:
                data["value"] = "N/A"
            if data.get("metric_name") is None:
                data["metric_name"] = "Reported Result"
            if data.get("sentence_id") is None:
                data["sentence_id"] = 0
        return data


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

        raw_results = values.get("results")
        if isinstance(raw_results, list):
            cleaned_results = []
            for item in raw_results:
                if isinstance(item, dict):
                    if item.get("value") is None and item.get("metric_name") is None:
                        continue
                cleaned_results.append(item)
            values["results"] = cleaned_results

        return values





class PaperExtraction(PaperExtractionLLMOutput):
    """
    Full paper extraction schema incorporating canonical paper metadata, confidence rating, and dynamic cluster fields.
    """
    paper_doi: str = Field(..., description="Canonical paper DOI identifier")
    public_paper_ref: str = Field("P1", description="Short paper display reference for synthesis citations (e.g. P1, P2)")
    extraction_confidence: Literal["HIGH", "LOW"] = Field("HIGH", description="HIGH if fewer than 3 scalar fields are null, else LOW")
    dynamic_fields: Dict[str, Optional[str]] = Field(default_factory=dict, description="Dynamic cluster-conditioned field extractions")
    dynamic_field_sentence_ids: Dict[str, Optional[int]] = Field(default_factory=dict, description="Sentence provenance for dynamic cluster fields")


class ExtractionClusterMember(BaseModel):
    """
    Paper membership inside a synthesis cluster, with boundary case indicator.
    """
    paper_doi: str = Field(..., description="Canonical paper DOI")
    public_paper_ref: str = Field("P1", description="Display reference (e.g. P1, P2)")
    is_boundary_case: bool = Field(False, description="True if paper plausibly fits >1 cluster")


class ExtractionCluster(BaseModel):
    """
    Discovered group/cluster of papers sharing similar methodology or approach.
    """
    cluster_label: str = Field(..., description="Short LLM-generated description (3-6 words)")
    cluster_order: int = Field(..., description="Display ordering index (1-based)")
    members: List[ExtractionClusterMember] = Field(default_factory=list, description="Member papers belonging to this cluster")
    cluster_fields: List[str] = Field(default_factory=list, description="List of dynamic field names generated for this cluster")
    schema_used: Literal["generic", "cluster_conditioned"] = Field("cluster_conditioned", description="Schema type used for extraction within this cluster")


class ClusterConditionedSchema(BaseModel):
    """
    Schema generated by LLM (1 call / cluster) containing cluster label and cluster-specific extraction fields.
    """
    cluster_label: str = Field(..., description="Short cluster label description (3 to 6 words)")
    cluster_fields: List[str] = Field(default_factory=list, description="List of 3 to 6 key extraction field names tailored to cluster theme")


class SectionRelinkMap(BaseModel):
    """
    Mapping of section keys (cluster labels or comparison subgroups) to eligible paper DOIs.
    Used by Phase D (Paper-Section Relinking) to scope citation and synthesis boundaries.
    """
    section_papers: Dict[str, List[str]] = Field(default_factory=dict, description="Map from section_key to list of eligible paper DOIs")




class PaperInputSchema(BaseModel):
    """
    Input paper metadata required for structured extraction and clustering.
    """
    paper_doi: str = Field(..., description="Canonical paper DOI")
    title: str = Field(..., description="Paper title")
    abstract: Optional[str] = Field(None, description="Paper abstract text (may be None/empty)")
    public_paper_ref: Optional[str] = Field(None, description="Optional display reference (e.g. P1)")
    citation_count: Optional[int] = Field(0, description="Citation count for recency/influence ranking")
    published_date: Optional[str] = Field(None, description="Publication date (YYYY or YYYY-MM-DD)")
    rank_position: Optional[int] = Field(0, description="Layer 1 discovery rank position used for tie-breaking")


class ComparisonTableEntry(BaseModel):
    """
    Single result entry inside a comparison table sub-group.
    """
    value: str = Field(..., description="Extracted result value text (e.g. '89.2%')")
    condition: Optional[str] = Field(None, description="Evaluation condition (e.g. 'zero-shot')")
    source_sentence_id: int = Field(..., description="Sentence index provenance within abstract")
    source_paper_doi: str = Field(..., description="Canonical paper DOI")
    public_paper_ref: str = Field("P1", description="Display reference (e.g. P1, P2)")


class ComparisonSubGroup(BaseModel):
    """
    Sub-group of result entries sharing exact (metric_name, dataset) pair within a cluster.
    """
    metric_name: str = Field(..., description="Name of evaluation metric")
    dataset: Optional[str] = Field(None, description="Benchmark dataset name")
    comparable: bool = Field(..., description="True if sub-group contains results from >= 2 distinct papers")
    entries: List[ComparisonTableEntry] = Field(default_factory=list, description="List of entries in sub-group")


class ClusterComparisonTable(BaseModel):
    """
    Comparative table representation for a single approach cluster.
    """
    cluster_label: str = Field(..., description="Cluster label text")
    sub_groups: List[ComparisonSubGroup] = Field(default_factory=list, description="Sub-groups within cluster")


class ComparisonTable(BaseModel):
    """
    Overall structured comparison table across all clusters.
    """
    clusters: List[ClusterComparisonTable] = Field(default_factory=list, description="Comparison tables per cluster")


class NarrativeSentence(BaseModel):
    """
    Individual validated narrative sentence with citation markers.
    """
    sentence_order: int = Field(..., description="Position order in narrative prose")
    sentence_text: str = Field(..., description="Sentence text content with inline [P_id] citations")
    cited_paper_refs: List[str] = Field(default_factory=list, description="Parsed public_paper_ref values (e.g. ['P1', 'P3'])")


class NarrativeSynthesis(BaseModel):
    """
    Complete prose narrative synthesis with sentence validation results.
    """
    text: str = Field("", description="Full combined prose narrative")
    sentences: List[NarrativeSentence] = Field(default_factory=list, description="List of validated surviving narrative sentences")
    excluded_sentences: List[Dict[str, Any]] = Field(default_factory=list, description="Dropped sentences failing Check A or Check B")
    missing_papers: List[str] = Field(default_factory=list, description="Public paper refs missing from narrative")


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
    papers: Optional[List[PaperInputSchema]] = None
    paper_dois: Optional[List[str]] = None


class SynthesisResponse(BaseModel):
    """
    Synthesis response containing extractions, clusters, final comparison table, and synthesized narrative.
    """
    status: Literal["COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"] = Field("COMPLETED", description="Overall synthesis run execution status")
    extractions: List[PaperExtraction] = Field(default_factory=list)
    clusters: List[ExtractionCluster] = Field(default_factory=list)
    comparison_table: ComparisonTable = Field(default_factory=ComparisonTable)
    section_relink_map: Optional[SectionRelinkMap] = Field(None, description="Paper-section relinking map for scoped citations")
    narrative: NarrativeSynthesis = Field(default_factory=NarrativeSynthesis)
    warning_data: Optional[Dict[str, Any]] = Field(None, description="Client-safe summary warning metadata")


# Phase Isolation Test DTO Schemas
class PhaseAClusterRequest(BaseModel):
    papers: List[PaperInputSchema] = Field(..., description="List of raw papers for Phase A clustering")


class PhaseBSchemaRequest(BaseModel):
    rep_papers: List[PaperInputSchema] = Field(..., description="Top representative papers for Phase B schema generation")


class PhaseBExtractRequest(BaseModel):
    cluster: ExtractionCluster = Field(..., description="Target cluster for extraction")
    papers: List[PaperInputSchema] = Field(..., description="Full paper pool map source")


class PhaseBExtractResponse(BaseModel):
    extractions: List[PaperExtraction] = Field(default_factory=list)
    triggered_safeguard: bool = Field(False, description="True if Heterogeneity Safeguard triggered generic fallback")


class PhaseCTableRequest(BaseModel):
    extractions: List[PaperExtraction] = Field(..., description="Paper extractions for Phase C table building")
    clusters: List[ExtractionCluster] = Field(..., description="Extraction clusters")


class PhaseDRelinkRequest(BaseModel):
    clusters: List[ExtractionCluster] = Field(..., description="Extraction clusters")
    comparison_table: ComparisonTable = Field(..., description="Phase C comparison table")


class PhaseENarrativeRequest(BaseModel):
    extractions: List[PaperExtraction] = Field(..., description="Paper extractions")
    comparison_table: ComparisonTable = Field(..., description="Phase C comparison table")
    raw_papers: List[PaperInputSchema] = Field(..., description="Raw papers for Abstract Passthrough")
    section_relink_map: SectionRelinkMap = Field(..., description="Phase D section relink map")







