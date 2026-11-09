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


# --- Structured Extraction & Scientific Claims Schema ---


class RhetoricalType(str, Enum):
    BACKGROUND = "BACKGROUND"
    OBJECTIVE = "OBJECTIVE"
    METHOD = "METHOD"
    RESULT = "RESULT"
    OTHER = "OTHER"


EntityType = Literal[
    "Task",
    "Method",
    "Metric",
    "Material",
    "OtherScientificTerm",
    "Generic",
    "Family",  # set by the admission step (DEC-ARCH-31): a broad category kept for the hierarchy, not a concept of its own
]


class EntityMention(BaseModel):
    text: str
    entity_type: EntityType
    span: tuple[int, int]
    concept_id: Optional[str] = None


class Claim(BaseModel):
    claim_id: str = Field(default_factory=lambda: str(uuid4()))
    paper_id: str
    text: str
    rhetorical_type: RhetoricalType
    entities: list[EntityMention] = Field(default_factory=list)


class SentenceUnit(BaseModel):
    """A self-contained rewrite of one clause of exactly one original sentence (DEC-ARCH-20, design §2.1)."""

    unit_id: str  # for example "s2.1"
    paper_id: str
    sentence_id: int  # 1-based id of the parent sentence (SplitSentence.sentence_id)
    parent_start: int  # offsets of the parent sentence in the original abstract
    parent_end: int
    text: str
    role: Optional[RhetoricalType] = None  # filled by P1
    mentions: list[EntityMention] = Field(default_factory=list)  # filled by P2; spans are offsets in `text`


class ConceptDraft(BaseModel):
    """Raw LLM concept: a cluster of marked mention ids and links to parent concept ids (DEC-ARCH-24)."""

    id: str
    name: str
    mentions: list[int] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)


class ConceptsDraft(BaseModel):
    concepts: list[ConceptDraft] = Field(default_factory=list)


class CanonicalConcept(BaseModel):
    concept_id: str = Field(default_factory=lambda: str(uuid4()))
    member_mentions: list[EntityMention] = Field(default_factory=list)
    definition: str
    parent_concept_ids: list[str] = Field(default_factory=list)


class OpenGapCandidate(BaseModel):
    text: str
    concept_id: Optional[str] = None
    # Coverage-grid gaps (P7): the empty Method x Task cell this gap comes from.
    method_concept_id: Optional[str] = None
    task_concept_id: Optional[str] = None


class SynthesisOutput(BaseModel):
    open_gaps: list[OpenGapCandidate] = Field(default_factory=list)

    @field_validator("open_gaps", mode="before")
    @classmethod
    def _coerce_open_gaps(cls, v: Any) -> Any:
        if isinstance(v, list):
            coerced = []
            for item in v:
                if isinstance(item, str):
                    coerced.append({"text": item, "concept_id": None})
                else:
                    coerced.append(item)
            return coerced
        return v


class PhrasedGapItem(BaseModel):
    id: int
    sentence: str


class PhrasedGapsPayload(BaseModel):
    items: list[PhrasedGapItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"items": data}
        return data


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


GROUP_PLAN_KINDS = ("common_approach", "contrast", "extension", "same_problem", "other")  # relation kinds a planned group may carry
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


class OutlineParagraphDraft(BaseModel):
    """One paragraph of the raw LLM answer of the outline step: its name and the sub-question it answers."""

    name: str
    question: str = ""


class OutlinePaperDraft(BaseModel):
    """One paper in the raw LLM answer: its number 1..N, the numbers of the paragraphs it belongs to (1 is the fixed
    Background paragraph, the paragraphs the model lists are numbered from 2) and one note on what it contributes."""

    id: int
    paragraphs: list[int] = Field(default_factory=list)
    note: str = ""

    @field_validator("paragraphs", mode="before")
    @classmethod
    def _coerce_paragraphs(cls, v: Any) -> Any:
        if isinstance(v, int) and not isinstance(v, bool):  # a bare number is a single paragraph
            return [v]
        return v


class OutlineDraft(BaseModel):
    """Raw LLM answer of the outline step (DEC-ARCH-32): the ordered paragraphs, then one entry per paper saying which
    paragraphs it belongs to. Code repairs it before it becomes an `Outline`."""

    paragraphs: list[OutlineParagraphDraft]
    papers: list[OutlinePaperDraft] = Field(default_factory=list)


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
    a_sentence: int
    b_sentence: int

    @field_validator("a", "b", mode="before")
    @classmethod
    def _label_text(cls, value: Any) -> Any:
        return f"R{value}" if isinstance(value, int) else value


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
    """A relation edge that passed code validation: two papers of one cluster, the relation and the unit number that
    carries it in each paper. For `builds_on`, `a` is the later work."""

    a_paper_id: str
    b_paper_id: str
    relation: str
    a_unit: int
    b_unit: int


class GroupPlanItemDraft(BaseModel):
    """One group of the raw LLM answer of the group planner: sentence units shown to the model as numbers 1..M."""

    rationale: str = ""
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
    rationale: str = ""  # the planner's own reasoning for the group; a trace, never evidence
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
    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    papers: list[Paper]
    extractions: list[Claim] = Field(default_factory=list)
    # DEC-ARCH-23: gated sentence units with roles, mentions and concept ids. `extractions` is always empty now and
    # stays only until the Claim consumers move to units.
    units: list[SentenceUnit] = Field(default_factory=list)
    concepts: list[CanonicalConcept] = Field(default_factory=list)
    outline: Optional[Outline] = None
    synthesis: SynthesisOutput
    related_work_markdown: str
    # P10 sidecar: every sentence of the sectioned writer with the unit ids it used, plus its diagnostics.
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
