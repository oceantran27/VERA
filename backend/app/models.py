from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    source: Literal["semantic_scholar", "arxiv"]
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


class UnitLink(BaseModel):
    """Link of a sentence unit to the previous unit of the same sentence (DEC-ARCH-20)."""

    to: str
    marker: str  # the connective verbatim from the parent sentence
    relation: Optional[str] = None  # low-trust label from a closed list, never used for decisions


class SentenceUnit(BaseModel):
    """A gated, self-contained clause tied to exactly one original sentence (DEC-ARCH-20, design §2.1)."""

    unit_id: str  # for example "s2.1"
    paper_id: str
    sentence_id: int  # 1-based id of the parent sentence (SplitSentence.sentence_id)
    parent_start: int  # offsets of the parent sentence in the original abstract
    parent_end: int
    text: str
    from_spans: list[tuple[int, int]] = Field(default_factory=list)  # verbatim fragments, offsets in the abstract
    link: Optional[UnitLink] = None
    role: Optional[RhetoricalType] = None  # filled by P1
    mentions: list[EntityMention] = Field(default_factory=list)  # filled by P2; spans are offsets in `text`
    fallback: bool = False  # the unit is the original sentence because the gate failed


class UnitLinkDraft(BaseModel):
    to: str
    marker: str
    relation: Optional[str] = None


class UnitDraft(BaseModel):
    """Raw LLM unit: ids and verbatim strings only, never offsets."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    text: str
    from_: list[str] = Field(default_factory=list, alias="from")
    link: Optional[UnitLinkDraft] = None


class SentenceDraft(BaseModel):
    id: str
    units: list[UnitDraft]


class UnitsDraft(BaseModel):
    """Raw LLM answer of the sentence-unit step, before the gate."""

    sentences: list[SentenceDraft]


class RolesDraft(BaseModel):
    """Raw LLM answer of the sentence-role step: unit id -> label string, validated by code."""

    roles: dict[str, str]


class MentionDraft(BaseModel):
    """Raw LLM mention: unit id and verbatim text, never offsets."""

    unit: str
    text: str
    type: str


class MentionsDraft(BaseModel):
    mentions: list[MentionDraft] = Field(default_factory=list)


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


class WriterSentence(BaseModel):
    """One sentence of the sectioned writer (P10) and the sentence units it used (design §5.2, sidecar)."""

    section: str
    text: str
    unit_ids: list[str] = Field(default_factory=list)


class WriterSectionDraft(BaseModel):
    name: str
    sentences: list[WriterSentence] = Field(default_factory=list)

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


class RelatedWorkDraft(BaseModel):
    markdown: str
    citation_flags: list[str] = Field(default_factory=list)
    sentences: list[WriterSentence] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ReportReference(BaseModel):
    label: str
    paper_id: str
    title: str
    source: Literal["semantic_scholar", "arxiv"]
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


class CitationVerdict(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    NEUTRAL = "NEUTRAL"


class CitationVerification(BaseModel):
    label: str
    paper_id: str
    sentence: str
    verdict: CitationVerdict
    confidence: float
    evidence_snippet: str = ""


class CitationVerificationReport(BaseModel):
    verifications: list[CitationVerification] = Field(default_factory=list)
    citation_precision: float = 0.0
    citation_recall: float = 0.0


GENERAL_CONTEXT_SECTION = "General context"


class OutlineSection(BaseModel):
    """One section of the intent-driven outline (DEC-ARCH-11): a name, what it covers and what belongs in it."""

    name: str
    definition: str
    criteria: str

    @model_validator(mode="after")
    def _normalize(self) -> "OutlineSection":
        self.name = " ".join(self.name.split())
        self.definition = " ".join(self.definition.split())
        self.criteria = " ".join(self.criteria.split())
        if not self.name or not self.definition or not self.criteria:
            raise ValueError("section name, definition and criteria must not be empty")
        if self.name.lower() == GENERAL_CONTEXT_SECTION.lower():
            raise ValueError(f"'{GENERAL_CONTEXT_SECTION}' is reserved for unmatched papers")
        return self


class OutlinePlan(BaseModel):
    """Raw LLM answer of the outline planner, before the section-count bounds are checked."""

    sections: list[OutlineSection]


class AssignmentDraft(BaseModel):
    """Raw LLM answer of the paper assigner: a primary section and optional secondary sections."""

    primary_section: str
    secondary_sections: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize(self) -> "AssignmentDraft":
        self.primary_section = " ".join(self.primary_section.split())
        self.secondary_sections = [" ".join(name.split()) for name in self.secondary_sections]
        return self


class PaperAssignment(BaseModel):
    paper_id: str
    primary_section: str
    secondary_sections: list[str] = Field(default_factory=list)
    order_agreement: bool = True  # forward and reversed section order gave the same primary section
    low_confidence: bool = False  # three passes gave three different primary sections


class Outline(BaseModel):
    """Intent-driven outline plus paper-to-section assignment (DEC-ARCH-11). Generated once per question."""

    sections: list[OutlineSection]
    assignments: list[PaperAssignment]
    diagnostics: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    prompt_version: str = ""
    model: str = ""

    @model_validator(mode="after")
    def _validate_outline(self) -> "Outline":
        names = [section.name for section in self.sections]
        if len(set(name.lower() for name in names)) != len(names):
            raise ValueError("section names must be unique")
        allowed = set(names)
        paper_ids = [assignment.paper_id for assignment in self.assignments]
        if len(set(paper_ids)) != len(paper_ids):
            raise ValueError("each paper must be assigned exactly once")
        primary_count = {name: 0 for name in names}
        for assignment in self.assignments:
            if assignment.primary_section == GENERAL_CONTEXT_SECTION:
                pass
            elif assignment.primary_section in allowed:
                primary_count[assignment.primary_section] += 1
            else:
                raise ValueError(f"unknown primary section: {assignment.primary_section}")
            for secondary in assignment.secondary_sections:
                if secondary not in allowed or secondary == assignment.primary_section:
                    raise ValueError(f"invalid secondary section: {secondary}")
        too_small = [name for name, count in primary_count.items() if count < 2]
        if too_small:
            raise ValueError(f"sections with fewer than 2 papers: {too_small}")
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
    citation_verification: Optional[CitationVerificationReport] = None
    outline: Optional[Outline] = None
    synthesis: SynthesisOutput
    related_work_markdown: str
    # P10 sidecar: every sentence of the sectioned writer with the unit ids it used, plus its diagnostics.
    writer_trace: list[WriterSentence] = Field(default_factory=list)
    writer_diagnostics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    references: list[ReportReference] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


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
