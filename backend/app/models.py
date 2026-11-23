"""Data transfer objects between the stages of the pipeline (Pydantic v2); definitions: .claude/docs/glossary.md section 3.

Groups, in pipeline order: `Paper`, `SentenceUnit` (Segment); the outline (Cluster); the edge drafts and edges (Relate); the writer output
(Write); the query frame and the presentation layer (Frame, Present); `ResearchReport`, the saved result of one run; the API
request and response types. Fields added after the first saved reports are optional or normalised by a validator, so every
older report still loads.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


PaperSource = Literal["semantic_scholar", "arxiv", "oarelatedwork"]


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    source: PaperSource
    url: Optional[str] = None
    year: Optional[int] = None
    authors: list[str] = Field(default_factory=list)
    doi: Optional[str] = None


# --- Structured Evidence Units Schema ---


class SentenceUnit(BaseModel):
    """An evidence unit: the original abstract sentence itself (DEC-ARCH-35)."""

    model_config = {"extra": "ignore"}

    unit_id: str  # for example "s2.1"
    paper_id: str
    sentence_id: int  # 1-based id of the parent sentence (SplitSentence.sentence_id)
    parent_start: int  # offsets of the parent sentence in the original abstract
    parent_end: int
    text: str


class SynthesisOutput(BaseModel):
    """Kept on purpose, do not remove or report as dead code: `open_gaps` is always empty since the gap-detection pipeline
    was removed (OQ-28), but stored reports, the evaluation and cost scripts, the tests and the frontend type still
    read the field, so dropping it would break loading old reports."""

    model_config = {"extra": "ignore"}
    open_gaps: list[str] = Field(default_factory=list)


class WriterSentence(BaseModel):
    """One sentence of the sectioned writer (P10) and the sentence units it used (design §5.2, sidecar)."""

    section: str
    text: str
    unit_ids: list[str] = Field(default_factory=list)
    relation: Optional[str] = None  # DEC-EVAL-21: relation kind of the group the sentence was planned from, if any

    @field_validator("unit_ids", mode="before")
    @classmethod
    def _coerce_unit_ids(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(item) for item in v if item is not None]
        return []


class WriterSectionDraft(BaseModel):
    name: str
    sentences: list[WriterSentence] = Field(default_factory=list)
    omitted: list[str] = Field(default_factory=list)  # group writer: member labels the units could not support

    @field_validator("omitted", mode="before")
    @classmethod
    def _coerce_omitted(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(item).strip() for item in v if item is not None and str(item).strip()]
        return []

    @field_validator("sentences", mode="before")
    @classmethod
    def _fill_section(cls, v: Any, info: Any) -> Any:
        # The model answers {"text", "unit_ids"}; the section name is filled from the parent.
        name = (info.data or {}).get("name", "")
        if isinstance(v, list):
            return [({"section": name, **item} if isinstance(item, dict) and "section" not in item else item) for item in v]
        return v


class WriterOutputSchema(BaseModel):
    sections: list[WriterSectionDraft] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"sections": data}
        return data


class RelatedWorkDraft(BaseModel):
    markdown: str
    citation_flags: list[str] = Field(default_factory=list)
    sentences: list[WriterSentence] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ReportReference(BaseModel):
    label: str
    paper_id: str
    title: str
    source: PaperSource
    year: Optional[int] = None
    url: Optional[str] = None


class ResearchQuestionRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    runtime: Optional["RuntimeSettings"] = None


class RuntimeSettings(BaseModel):
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_temperature: Optional[float] = None
    embedding_backend: Optional[str] = None
    embedding_model: Optional[str] = None
    local_embedding_model: Optional[str] = None
    semantic_scholar_api_key: Optional[str] = None
    use_frame: Optional[bool] = None  # True = run the query frame for this request (DEC-ARCH-39)


RELATIONS = ("conflict", "builds_on", "support", "alternative")  # Relate relations in priority order (DEC-ARCH-36); also the kind of a planned group
GROUP_PLAN_KINDS = RELATIONS + ("other",)  # kinds a planned group may carry; "other" only catches an unknown kind of a legacy planner answer
GROUP_PLAN_SINGLE = "single"  # kind of a planned sentence about one paper that fits no group


BACKGROUND_SECTION_NAME = "Background"  # the fixed first paragraph of every outline (papers the topic builds on)
BACKGROUND_SECTION_DEFINITION = "Which models, methods, theory, tools and resources does the topic build on?"


class OutlineSection(BaseModel):
    """One paragraph of the outline (DEC-ARCH-32): a name, the sub-question it answers (`definition`) and the papers that
    help answer it. A paper may belong to several sections. `paper_notes` holds the planner's one-clause remark per
    paper: guidance for the writer, never evidence."""

    name: str
    definition: str
    paper_ids: list[str] = Field(default_factory=list)
    paper_notes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize(self) -> "OutlineSection":
        self.name = " ".join(self.name.split())
        self.definition = " ".join(self.definition.split())
        if not self.name or not self.definition:
            raise ValueError("section name and definition must not be empty")
        if not self.paper_ids:
            raise ValueError("a section needs at least one paper")
        if len(set(self.paper_ids)) != len(self.paper_ids):
            raise ValueError("a paper may appear only once in a section")
        stray = set(self.paper_notes) - set(self.paper_ids)
        if stray:
            raise ValueError(f"notes for papers outside the section: {sorted(stray)}")
        return self


class OutlineGroupNameDraft(BaseModel):
    """The raw LLM name of one algorithmic paper group: its number 1..G, a paragraph name and the sub-question it answers."""

    id: int
    name: str = ""
    question: str = ""


class OutlineGroupsDraft(BaseModel):
    """Raw LLM answer of the cluster-outline naming step: one entry per paper group. Code checks it before it becomes an `Outline`."""

    groups: list[OutlineGroupNameDraft]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"groups": data}
        return data


class EdgeDraft(BaseModel):
    """One raw LLM relation edge between two papers of a cluster (refactor plan Step 4b): papers by label ("R3"), the
    evidence of each end as a unit number of this run's cards, and the relation name."""

    a: str
    b: str
    relation: str = ""
    a_sentences: list[int] = Field(default_factory=list)  # any number of sentences of paper "a", in any order; `validate_edges` needs at least one valid
    b_sentences: list[int] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _single_sentence(cls, data: Any) -> Any:
        """The earlier answer shape gave one number as `a_sentence` / `b_sentence`; it becomes a list of one."""
        if isinstance(data, dict):
            data = dict(data)
            for end in ("a", "b"):
                single = data.pop(f"{end}_sentence", None)
                if single is not None and not data.get(f"{end}_sentences"):
                    data[f"{end}_sentences"] = [single]
        return data

    @field_validator("a", "b", mode="before")
    @classmethod
    def _label_text(cls, value: Any) -> Any:
        return f"R{value}" if isinstance(value, int) else value

    @field_validator("a_sentences", "b_sentences", mode="before")
    @classmethod
    def _sentence_list(cls, value: Any) -> Any:
        if value is None:
            return []
        return [value] if isinstance(value, int) else value


class EdgesDraft(BaseModel):
    """Raw LLM answer of the edge step for one cluster, before code validates it."""

    edges: list[EdgeDraft]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"edges": data}
        return data


class PlanEdge(BaseModel):
    """A relation edge that passed code validation: two papers of one cluster, the relation and the unit numbers that
    carry it in each paper (at least one each, ascending, so in abstract order). For `builds_on`, `a` is the later work."""

    a_paper_id: str
    b_paper_id: str
    relation: str
    a_units: list[int] = Field(default_factory=list)  # never empty on a validated edge (`validate_edges`)
    b_units: list[int] = Field(default_factory=list)


class ReportEdge(BaseModel):
    """A validated Relate relation edge as stored in a report: the outline section (cluster) it was found in, the two papers,
    the relation and the unit of each paper (`SentenceUnit.unit_id`, unique only together with its paper) that carries
    it. For `builds_on`, `a` is the later work. Built by code from validated edges, never from model text."""

    section: str
    relation: str
    a_paper_id: str
    b_paper_id: str
    a_unit_ids: list[str]
    b_unit_ids: list[str]

    @model_validator(mode="before")
    @classmethod
    def _single_unit(cls, data: Any) -> Any:
        """Reports saved before an edge carried several units hold one `a_unit_id` / `b_unit_id`; it becomes a list of one."""
        if isinstance(data, dict):
            data = dict(data)
            for end in ("a", "b"):
                single = data.pop(f"{end}_unit_id", None)
                if single is not None and f"{end}_unit_ids" not in data:
                    data[f"{end}_unit_ids"] = [single]
        return data


class QueryFrameDraft(BaseModel):
    """Raw LLM answer of the aspect step `Q`, before code checks it."""

    aspects: list[str]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"aspects": data}
        return data


class Aspect(BaseModel):
    """An aspect of the query that passed code checks: an English academic label (DEC-ARCH-37)."""

    label: str


class QueryFrame(BaseModel):
    """The aspects of the query (DEC-ARCH-37). Never cut by position; `warnings` records a count above the cap."""

    aspects: list[Aspect] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    prompt_version: str = ""
    model: str = ""


class MatrixRowDraft(BaseModel):
    """One row of the raw `A` answer: an aspect label and the unit numbers 1..M that state it."""

    aspect: str
    units: list[int] = Field(default_factory=list)


class AspectMatrixDraft(BaseModel):
    """Raw LLM answer of the aspect–evidence step `A`, before code checks it."""

    matrix: list[MatrixRowDraft]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"matrix": data}
        return data


class UnitRef(BaseModel):
    """A sentence unit by its paper and unit id (a unit id is unique only together with its paper)."""

    paper_id: str
    unit_id: str


class AspectEvidence(BaseModel):
    """A row of the checked aspect matrix: the units that state the aspect, or `found=False` ("not stated in the abstracts
    of the given papers", unverified)."""

    aspect: str
    found: bool
    units: list[UnitRef] = Field(default_factory=list)


class PresentationEvidence(BaseModel):
    """One original abstract sentence shown in the presentation layer, with the label of its paper."""

    label: str
    paper_id: str
    unit_id: str
    text: str


class PresentationItem(BaseModel):
    """One entry of the presentation layer: a templated `lead` (no content claim) and verbatim evidence sentences."""

    lead: str
    section: Optional[str] = None
    evidence: list[PresentationEvidence] = Field(default_factory=list)
    branches: list[list[PresentationEvidence]] = Field(default_factory=list)  # `approaches`: one list per connected group of one section


class SmoothDraftItem(BaseModel):
    item: int
    text: str


class SmoothDraft(BaseModel):
    """Raw LLM answer of the smoothing step: one text per numbered item of the presentation layer."""

    items: list[SmoothDraftItem]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"items": data}
        return data


class DirectAnswerDraft(BaseModel):
    """Raw LLM answer of the direct-answer step."""

    summary: str


class SmoothedItem(BaseModel):
    """The smoothed text of one presentation item; its original sentences stay in `evidence` for the reader to check."""

    lead: str
    evidence: list[PresentationEvidence] = Field(default_factory=list)
    text: str


class DirectAnswer(BaseModel):
    """Short answer at the head of the report (author's decision, DEC-ARCH-37). Free wording, checked only by the reader."""

    summary: str
    prompt_version: str = ""
    model: str = ""


class Presentation(BaseModel):
    """Presentation layer (DEC-ARCH-37), built by code from a report; empty parts stay empty and are not shown."""

    understood: list[PresentationItem] = Field(default_factory=list)
    coverage: list[PresentationItem] = Field(default_factory=list)
    approaches: list[PresentationItem] = Field(default_factory=list)
    common: list[PresentationItem] = Field(default_factory=list)
    tradeoffs: list[PresentationItem] = Field(default_factory=list)
    section_questions: list[PresentationItem] = Field(default_factory=list)
    smoothed: list[SmoothedItem] = Field(default_factory=list)  # model step, optional
    direct_answer: Optional[DirectAnswer] = None  # model step, optional


class GroupPlanItemDraft(BaseModel):
    """One group of a planner answer (the edge planner builds it from the edges): sentence units as numbers 1..M."""

    kind: str = ""
    point: str = ""
    unit_ids: list[int] = Field(default_factory=list)


class GroupPlanDraft(BaseModel):
    """Raw LLM answer of the group planner, before code repairs it."""

    groups: list[GroupPlanItemDraft]

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"groups": data}
        return data


class GroupPlanItem(BaseModel):
    """One planned sentence of the group-plan writer (DEC-EVAL-21): a group of at least two papers with the units that
    carry its shared point, or a single paper that fits no group."""

    item_id: str  # "G1".. for groups, "S1".. for single-paper sentences
    kind: str  # one of GROUP_PLAN_KINDS, or "single"
    point: str = ""
    paper_ids: list[str]
    unit_numbers: list[int]  # unit numbers of this run's cards (unit ids repeat across papers, so they cannot key a unit)


class Outline(BaseModel):
    """Paragraph outline of the related work (DEC-ARCH-32): sections that each answer one sub-question, with the papers
    that help answer it. Every input paper belongs to at least one section and may belong to several (the builder
    guarantees it and raises otherwise). Generated once per question."""

    sections: list[OutlineSection]
    diagnostics: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    prompt_version: str = ""
    model: str = ""

    @model_validator(mode="after")
    def _validate_outline(self) -> "Outline":
        names = [section.name for section in self.sections]
        if len(set(name.lower() for name in names)) != len(names):
            raise ValueError("section names must be unique")
        if BACKGROUND_SECTION_NAME in names and names[0] != BACKGROUND_SECTION_NAME:
            raise ValueError("the Background section must be the first section")
        return self


class ResearchReport(BaseModel):
    model_config = {"extra": "ignore"}

    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    papers: list[Paper]
    units: list[SentenceUnit] = Field(default_factory=list)
    outline: Optional[Outline] = None
    edges: list[ReportEdge] = Field(default_factory=list)  # Relate edges kept by code; empty for `vera-noedges` and older reports
    synthesis: SynthesisOutput = Field(default_factory=SynthesisOutput)
    query_frame: Optional[QueryFrame] = None  # DEC-ARCH-37; None for reports of the `vera` arm and older reports
    aspect_matrix: list[AspectEvidence] = Field(default_factory=list)
    presentation: Optional[Presentation] = None
    related_work_markdown: str
    # Sidecar: every sentence of the group writer with the unit ids it used, plus its diagnostics.
    writer_trace: list[WriterSentence] = Field(default_factory=list)
    writer_diagnostics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    references: list[ReportReference] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("outline", mode="before")
    @classmethod
    def _drop_outline_of_an_older_format(cls, value: Any) -> Any:
        """A report saved before DEC-ARCH-32 holds an outline with `assignments`. It is read as no outline (never
        converted), so that the extraction of an older run can still be reused through `--extraction-db`."""
        if isinstance(value, dict) and "assignments" in value:
            return None
        return value


class ReportSummary(BaseModel):
    id: str
    question: str
    created_at: datetime
    paper_count: int
    warning_count: int


class ReportSearchHit(BaseModel):
    report: ReportSummary
    score: float


class PublicRuntimeConfig(BaseModel):
    llm_provider: str
    llm_model: str
    llm_base_url: Optional[str] = None
    llm_temperature: float
    embedding_backend: str
    embedding_model: Optional[str] = None
    local_embedding_model: str
    semantic_scholar_api_key_configured: bool


class StatusEvent(BaseModel):
    event: Literal[
        "queued",
        "agent_started",
        "agent_progress",
        "agent_completed",
        "done",
        "error",
    ]
    message: str
    report_id: Optional[str] = None
    agent: Optional[str] = None
    data: dict = Field(default_factory=dict)


class QueryPlan(BaseModel):
    """LLM-planned search queries (DEC-ARCH-13): one normalized query plus exactly two facet sub-queries."""

    normalized_query: str
    sub_queries: list[str]

    @model_validator(mode="after")
    def _validate_plan(self) -> "QueryPlan":
        self.normalized_query = " ".join(self.normalized_query.split())
        self.sub_queries = [" ".join(query.split()) for query in self.sub_queries]
        if not self.normalized_query:
            raise ValueError("normalized_query must not be empty")
        if len(self.sub_queries) != 2:
            raise ValueError(f"expected exactly 2 sub_queries, got {len(self.sub_queries)}")
        keys = [self.normalized_query.lower(), *(query.lower() for query in self.sub_queries)]
        if any(not key for key in keys):
            raise ValueError("sub_queries must not be empty")
        if len(set(keys)) != len(keys):
            raise ValueError("normalized_query and sub_queries must all differ")
        return self

    @property
    def queries(self) -> list[str]:
        return [self.normalized_query, *self.sub_queries]


class SearchResults(BaseModel):
    papers: list[Paper]
    warnings: list[str] = Field(default_factory=list)
    query_plan: Optional[QueryPlan] = None
