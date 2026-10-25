from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import time
from typing import Awaitable, Callable, Literal, Optional

os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tempfile.gettempdir(), "researchpilot-dspy-cache"))

import numpy  # Must be imported before dspy to prevent lazy_import circular dependency
import dspy

from app.config import Settings
from app.embeddings import EmbeddingService
from app.llm import dspy_context, parse_json_payload
from app.models import (
    GENERAL_CONTEXT_SECTION,
    CanonicalConcept,
    Claim,
    CitationVerdict,
    OpenGapCandidate,
    Outline,
    Paper,
    RelatedWorkDraft,
    ReportReference,
    ResearchReport,
    RhetoricalType,
    SearchResults,
    SentenceUnit,
    StatusEvent,
    SynthesisOutput,
    WriterOutputSchema,
    WriterSentence,
)
from app.services.citation_verification import CitationVerificationAgent
from app.services.concept_graph import build_concept_graph
from app.services.hierarchy_resolution import (
    CoverageGap,
    PaperRelation,
    build_coverage_grid,
    filter_valid_open_gaps,
    paper_relations,
)
from app.services.outline import OutlineBuilder, build_outline
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.search import PAPER_LIMIT, SearchAgent
from app.services.sentence_mentions import extract_mentions
from app.services.sentence_roles import assign_roles
from app.services.sentence_units import decompose_abstract
from app.vector_store import QdrantArtifactStore

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]


UnitExtractor = Callable[[Paper, Settings], tuple[list[SentenceUnit], list[str]]]


def extract_paper_units(
    paper: Paper, settings: Settings, llm: Optional[Callable[[str], str]] = None
) -> tuple[list[SentenceUnit], list[str]]:
    """P0c -> P1 -> P2 over one abstract (DEC-ARCH-23): gated sentence units, then roles, then mentions.
    Synchronous (the pipeline runs it in a thread); returns the units and every step's warnings."""

    units_result = decompose_abstract(paper.id, paper.abstract or "", settings, llm)
    warnings = list(units_result.warnings)
    if not units_result.units:
        return [], warnings
    roles_result = assign_roles(paper.id, units_result.units, settings, llm)
    warnings.extend(roles_result.warnings)
    mentions_result = extract_mentions(paper.id, roles_result.units, settings, llm)
    warnings.extend(mentions_result.warnings)
    return mentions_result.units, warnings


class GraphConditionedWriterSignature(dspy.Signature):
    """Write an academic-style related work section in markdown, grounded ONLY in the
    given evidence graph (claims with paper_id, and typed edges between them). Every
    inline citation [Rn] you use MUST correspond to a paper_id that appears in
    claims_json for a claim you are actually discussing in that sentence — never cite
    a paper for content it doesn't have a claim about, and never invent content beyond
    what claims_json/edges_json state.

    Hard rules:
    1. NEVER attach a citation label to a sentence about an open research gap or future
       work (see open_gaps_json) — a gap is an absence of evidence, not a paper's claim.
    2. For a compound sentence describing claims from two different papers, place each
       citation label immediately after the specific clause it supports — do not merge
       both labels at the end of the sentence when only one paper supports each half.
    3. Use SUPPORTS/CONTRADICTS/EXTENDS edges (edges_json) as the source of truth for
       describing consensus, contradiction, and extension between papers.
    """

    question = dspy.InputField()
    claims_json = dspy.InputField(desc="Graph nodes: claim_id, paper_id, text, rhetorical_type.")
    edges_json = dspy.InputField(desc="Graph edges: source_claim_id, target_claim_id, relation.")
    open_gaps_json = dspy.InputField(desc="Open research gap candidates — never cite these.")
    bibliography_json = dspy.InputField()
    markdown = dspy.OutputField(
        desc="Markdown only. Use inline citation labels like [R1], [R2]. End with a '## References' section listing the labels."
    )


class GapPhrasingSignature(dspy.Signature):
    """Phrase one grounded research gap as a single plain sentence. The gap is already established:
    no paper in the surveyed set applies the method to the task. Mention both the method and the task
    exactly as given, optionally contrasting with other_tasks and other_methods. Never add facts, never
    cite papers, never use bracketed labels. Return the sentence only.
    """

    method = dspy.InputField()
    task = dspy.InputField()
    other_tasks = dspy.InputField(desc="Tasks the method is used for in the surveyed set.")
    other_methods = dspy.InputField(desc="Methods used for the task in the surveyed set.")
    sentence = dspy.OutputField(desc="One sentence, no citation labels.")


class GapPhraser(dspy.Module):
    """P7: the LLM only phrases a gap the coverage grid already found (design §5.1). The sentence must
    contain the method and task names verbatim and no citation label; otherwise (or on LLM failure) the
    fixed template is used."""

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(GapPhrasingSignature)

    def forward(self, gap: CoverageGap) -> str:
        try:
            prediction = self.predictor(
                method=gap.method_name,
                task=gap.task_name,
                other_tasks=json.dumps(list(gap.other_tasks), ensure_ascii=False),
                other_methods=json.dumps(list(gap.other_methods), ensure_ascii=False),
            )
            sentence = " ".join(str(prediction.sentence).split())
        except Exception as exc:
            logger.warning("Gap phrasing failed for (%r, %r): %s", gap.method_name, gap.task_name, exc)
            return gap.template_text()
        if gap.method_name in sentence and gap.task_name in sentence and "[R" not in sentence:
            return sentence
        return gap.template_text()


def units_to_claims(units: list[SentenceUnit]) -> list[Claim]:
    """Pseudo-Claims (claim_id = paper_id:unit_id) so the flat WriterAgent can read sentence units when there is no outline."""

    return [
        Claim(
            claim_id=f"{unit.paper_id}:{unit.unit_id}",
            paper_id=unit.paper_id,
            text=unit.text,
            rhetorical_type=unit.role or RhetoricalType.OTHER,
            entities=unit.mentions,
        )
        for unit in units
    ]


_CITATION_TAG_PATTERN = re.compile(r"\[R(\d+)\]")


def _extract_citation_labels(text: str) -> list[str]:
    return [f"R{match}" for match in _CITATION_TAG_PATTERN.findall(text)]


def _flag_untraceable_citations(markdown: str, label_to_paper_id: dict[str, str], valid_paper_ids: set[str]) -> list[str]:
    """Structural flag pass at generate time (distinct from post-hoc NLI verification).
    A citation is untraceable if its paper has no Claim at all in the evidence graph.
    """

    body = markdown.split("## References", 1)[0]
    flags: list[str] = []
    for label in dict.fromkeys(_extract_citation_labels(body)):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None or paper_id not in valid_paper_ids:
            flags.append(f"Citation [{label}] does not trace to any claim in the evidence graph.")
    return flags


class WriterAgent(dspy.Module):
    """Flat writer: reads Claim nodes with paper_id to draft a grounded Related Work section.
    The signature still has an edges input; no edge stage exists any more, so it always receives an empty list.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(GraphConditionedWriterSignature)

    def forward(
        self,
        question: str,
        claims: list[Claim],
        open_gaps: list[OpenGapCandidate],
        papers: list[Paper],
    ) -> RelatedWorkDraft:
        bibliography = [
            {
                "label": f"R{index}",
                "paper_id": paper.id,
                "title": paper.title,
                "year": paper.year,
                "source": paper.source,
                "url": paper.url,
            }
            for index, paper in enumerate(papers, start=1)
        ]
        claims_payload = [
            {
                "claim_id": claim.claim_id,
                "paper_id": claim.paper_id,
                "text": claim.text,
                "rhetorical_type": claim.rhetorical_type.value,
            }
            for claim in claims
        ]
        prediction = self.predictor(
            question=question,
            claims_json=json.dumps(claims_payload, indent=2),
            edges_json="[]",
            open_gaps_json=json.dumps(
                [gap.model_dump(mode="json", exclude={"method_concept_id", "task_concept_id"}) for gap in open_gaps],
                indent=2,
            ),
            bibliography_json=json.dumps(bibliography, indent=2),
        )
        markdown = prediction.markdown.strip()

        label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
        valid_paper_ids = {claim.paper_id for claim in claims}
        flags = _flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids)

        return RelatedWorkDraft(markdown=markdown, citation_flags=flags)


# --- P10 sectioned writer (DEC-ARCH-18, design §5.2) ---

SECTIONED_WRITER_ATTEMPTS = 2
_NO_POSITION = 10**9


class SectionedWriterSignature(dspy.Signature):
    """Write a Related Work section as one paragraph per outline section, grounded ONLY in the evidence given in
    sections_json. Each entry of sections_json is a section with its papers in the order they must be discussed.
    A paper has a citation label (for example "R3") and either numbered sentence units (unit_id, role, text) or an
    abstract.

    Hard rules:
    1. Write sentences for every section, in the given section order. A section holds at most max_sentences
       sentences; fewer is fine. A section marked general_context gets a short paragraph.
    2. Inside a section cite ONLY the papers listed in its "papers". A paper listed in "cross_reference_papers" may
       be cited in at most one sentence of that section, and only to point to it. Never cite a paper in a section
       that does not list it.
    3. Put the citation label immediately after the clause it supports, written as [R3]. Never invent a label.
    4. Use only what the sentence units (or abstracts) of the cited paper state. Add no fact, number or claim
       beyond them. For every sentence list in unit_ids the ids of the units of the cited papers that support it
       (an empty list when the paper came with an abstract only).
    5. Follow the paper order of the section. Use "relations" (alternative methods for the same task, or the same
       method applied to another task) to contrast or connect papers of the section; relations are not evidence
       and carry no citation by themselves.
    6. Do not write about research gaps, future work or limitations beyond what the units state.
    """

    question = dspy.InputField()
    sections_json = dspy.InputField(desc="Ordered sections with papers, evidence, relations and max_sentences.")
    sections_output = dspy.OutputField(
        desc='JSON object: {"sections": [{"name": str, "sentences": [{"text": str, "unit_ids": [str]}]}]}. '
        "name is copied from sections_json; text carries inline [Rn] labels."
    )


def _concept_walk_positions(concepts: list[CanonicalConcept]) -> dict[str, int]:
    """Position of each concept in a parents-first walk of the P3 tree (heuristic order, design §5.2.4)."""

    known = {concept.concept_id for concept in concepts}
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for concept in concepts:
        parents = [parent for parent in concept.parent_concept_ids if parent in known]
        if not parents:
            roots.append(concept.concept_id)
        for parent in parents:
            children.setdefault(parent, []).append(concept.concept_id)
    positions: dict[str, int] = {}
    stack = sorted(roots, reverse=True)
    while stack:
        current = stack.pop()
        if current in positions:
            continue
        positions[current] = len(positions)
        stack.extend(sorted(children.get(current, []), reverse=True))
    for concept_id in sorted(known - set(positions)):  # cycles are not roots; keep the order deterministic
        positions[concept_id] = len(positions)
    return positions


def order_papers_in_section(
    paper_ids: list[str],
    papers_by_id: dict[str, Paper],
    units: list[SentenceUnit],
    concepts: list[CanonicalConcept],
) -> list[str]:
    """Publication year ascending, then the paper's first Method concept in the P3 tree (parent first), then paper_id.
    The priority is an unsourced heuristic. Papers without a year or a Method concept come last."""

    positions = _concept_walk_positions(concepts)
    method_position: dict[str, int] = {}
    for unit in units:
        for mention in unit.mentions:
            if mention.entity_type == "Method" and mention.concept_id in positions:
                method_position[unit.paper_id] = min(
                    method_position.get(unit.paper_id, _NO_POSITION), positions[mention.concept_id]
                )

    def key(paper_id: str) -> tuple[int, int, str]:
        year = papers_by_id[paper_id].year
        return (year if year is not None else _NO_POSITION, method_position.get(paper_id, _NO_POSITION), paper_id)

    return sorted(paper_ids, key=key)


def build_section_plan(
    outline: Outline,
    papers: list[Paper],
    units: list[SentenceUnit],
    concepts: list[CanonicalConcept],
    relations: list[PaperRelation],
    evidence: Literal["units", "abstracts"],
    sentences_per_paper: int,
) -> tuple[list[dict], list[str]]:
    """Deterministic plan the writer receives: sections in outline order (General context last), each with its papers in
    reading order, their evidence, grid relations and a sentence cap. Returns the plan and the ids of papers left out
    because they have no sentence unit (units evidence only)."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    units_by_paper: dict[str, list[SentenceUnit]] = {}
    for unit in units:
        units_by_paper.setdefault(unit.paper_id, []).append(unit)
    left_out = (
        [paper.id for paper in papers if paper.id not in units_by_paper] if evidence == "units" else []
    )

    def paper_entry(paper_id: str) -> dict:
        paper = papers_by_id[paper_id]
        entry: dict = {"label": label_of[paper_id], "title": paper.title, "year": paper.year}
        if evidence == "units":
            entry["units"] = [
                {"unit_id": unit.unit_id, "role": (unit.role or RhetoricalType.OTHER).value, "text": unit.text}
                for unit in units_by_paper[paper_id]
            ]
        else:
            entry["abstract"] = paper.abstract
        return entry

    def usable(paper_ids: list[str]) -> list[str]:
        return [paper_id for paper_id in paper_ids if paper_id not in left_out]

    primary: dict[str, list[str]] = {}
    secondary: dict[str, list[str]] = {}
    for assignment in outline.assignments:
        primary.setdefault(assignment.primary_section, []).append(assignment.paper_id)
        for name in assignment.secondary_sections:
            secondary.setdefault(name, []).append(assignment.paper_id)

    plan: list[dict] = []
    section_defs = [(s.name, s.definition, False) for s in outline.sections]
    if GENERAL_CONTEXT_SECTION in primary:
        section_defs.append((GENERAL_CONTEXT_SECTION, "Papers that fit no other section.", True))
    for name, definition, is_general in section_defs:
        members = order_papers_in_section(usable(primary.get(name, [])), papers_by_id, units, concepts)
        if not members:
            continue
        member_set = set(members)
        entry = {
            "name": name,
            "definition": definition,
            "general_context": is_general,
            "max_sentences": math.ceil(sentences_per_paper * len(members)),
            "papers": [paper_entry(paper_id) for paper_id in members],
            "cross_reference_papers": [
                paper_entry(paper_id)
                for paper_id in order_papers_in_section(
                    usable(secondary.get(name, [])), papers_by_id, units, concepts
                )
            ],
            "relations": [],
        }
        if evidence == "units":
            entry["relations"] = [
                {
                    "papers": [label_of[relation.paper_a], label_of[relation.paper_b]],
                    "kind": relation.kind,
                    "concept": relation.concept_name,
                }
                for relation in relations
                if relation.paper_a in member_set and relation.paper_b in member_set
            ]
        plan.append(entry)
    return plan, left_out


def assemble_sectioned_draft(
    plan: list[dict],
    output: WriterOutputSchema,
    outline: Outline,
    papers: list[Paper],
    units: list[SentenceUnit],
    open_gaps: list[OpenGapCandidate],
    evidence: Literal["units", "abstracts"],
    left_out: Optional[list[str]] = None,
) -> RelatedWorkDraft:
    """Deterministic post-processing of the writer answer (design §5.2.7): applies the sentence cap, assembles the
    markdown (section headings, grid gaps without citations, References), records the sidecar and counts leakage.
    Nothing is dropped except sentences over the cap."""

    label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    primary_of = {a.paper_id: a.primary_section for a in outline.assignments}
    secondary_of = {a.paper_id: set(a.secondary_sections) for a in outline.assignments}
    unit_ids_by_paper: dict[str, set[str]] = {}
    for unit in units:
        unit_ids_by_paper.setdefault(unit.paper_id, set()).add(unit.unit_id)
    answered = {}
    for section in output.sections:
        answered.setdefault(section.name, section.sentences)

    flags: list[str] = []
    trace: list[WriterSentence] = []
    blocks: list[str] = []
    cited_labels: set[str] = set()
    counters = {"sentences": 0, "citations": 0, "leaked": 0, "secondary": 0, "truncated": 0, "without_units": 0}
    sentences_per_section: dict[str, int] = {}
    missing_sections: list[str] = []
    plan_names = {entry["name"] for entry in plan}
    for known in output.sections:
        if known.name not in plan_names:
            flags.append(f"Writer returned unknown section '{known.name}'; it was ignored.")

    for entry in plan:
        name = entry["name"]
        raw = [s for s in answered.get(name, []) if s.text.strip()]
        if name not in answered or not raw:
            missing_sections.append(name)
            flags.append(f"Writer returned no sentences for section '{name}'.")
        kept = raw[: entry["max_sentences"]]
        if len(raw) > len(kept):
            counters["truncated"] += len(raw) - len(kept)
            flags.append(
                f"Section '{name}' had {len(raw)} sentences over its cap of {entry['max_sentences']}; "
                f"{len(raw) - len(kept)} dropped."
            )
        sentences_per_section[name] = len(kept)
        texts: list[str] = []
        for sentence in kept:
            text = " ".join(sentence.text.split())
            labels = list(dict.fromkeys(_extract_citation_labels(text)))
            counters["sentences"] += 1
            for label in labels:
                paper_id = label_to_paper_id.get(label)
                cited_labels.add(label)
                counters["citations"] += 1
                if paper_id is None:
                    continue  # reported by _flag_untraceable_citations below
                if primary_of.get(paper_id) == name:
                    continue
                if name in secondary_of.get(paper_id, set()):
                    counters["secondary"] += 1
                    continue
                counters["leaked"] += 1
                flags.append(
                    f"Leakage: [{label}] is cited in section '{name}' but belongs to "
                    f"'{primary_of.get(paper_id, 'no section')}'."
                )
            unit_ids = list(dict.fromkeys(sentence.unit_ids))
            if evidence == "units":
                cited_papers = [label_to_paper_id[l] for l in labels if l in label_to_paper_id]
                if labels and not unit_ids:
                    counters["without_units"] += 1
                for unit_id in unit_ids:
                    if not any(unit_id in unit_ids_by_paper.get(p, set()) for p in cited_papers):
                        flags.append(
                            f"Section '{name}' lists unit id '{unit_id}' that does not belong to a cited paper."
                        )
            trace.append(WriterSentence(section=name, text=text, unit_ids=unit_ids))
            texts.append(text)
        if texts:
            blocks.append(f"## {name}\n\n" + " ".join(texts))

    gap_texts = [gap.text.strip() for gap in open_gaps if gap.text.strip()]
    if gap_texts:
        blocks.append("## Research gaps\n\n" + " ".join(gap_texts))
    body = "\n\n".join(blocks)

    reference_lines = []
    for label in sorted(cited_labels, key=lambda l: int(l[1:])):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None:
            continue
        paper = papers_by_id[paper_id]
        line = f"- [{label}] {paper.title}"
        if paper.year is not None:
            line += f" ({paper.year})"
        if paper.url:
            line += f". {paper.url}"
        reference_lines.append(line)
    markdown = body + "\n\n## References\n\n" + "\n".join(reference_lines)

    valid_paper_ids = set(unit_ids_by_paper) if evidence == "units" else set(papers_by_id)
    flags.extend(_flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids))

    citations = counters["citations"]
    diagnostics = {
        "evidence": evidence,
        "sentences": counters["sentences"],
        "sentences_per_section": sentences_per_section,
        "citations": citations,
        "leaked_citations": counters["leaked"],
        "leakage_rate": counters["leaked"] / citations if citations else 0.0,
        "secondary_citations": counters["secondary"],
        "citation_density": citations / counters["sentences"] if counters["sentences"] else 0.0,
        "truncated_sentences": counters["truncated"],
        "sentences_without_units": counters["without_units"],
        "missing_sections": missing_sections,
        "papers_without_units": list(left_out or []),
    }
    return RelatedWorkDraft(markdown=markdown, citation_flags=flags, sentences=trace, diagnostics=diagnostics)


class SectionedWriterAgent(dspy.Module):
    """P10 V0: one call that writes one paragraph per outline section (design §5.2). The model returns sentences with
    inline [Rn] labels and the unit ids they used; code orders the sections and papers, applies the cap, assembles
    the markdown and the sidecar and counts leakage."""

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(SectionedWriterSignature)

    def forward(
        self,
        question: str,
        outline: Outline,
        papers: list[Paper],
        units: list[SentenceUnit],
        concepts: list[CanonicalConcept],
        open_gaps: list[OpenGapCandidate],
        relations: Optional[list[PaperRelation]] = None,
        evidence: Literal["units", "abstracts"] = "units",
        sentences_per_paper: int = 2,
    ) -> RelatedWorkDraft:
        plan, left_out = build_section_plan(
            outline, papers, units, concepts, relations or [], evidence, sentences_per_paper
        )
        if not plan:
            raise ValueError("No outline section has a paper with evidence for the sectioned writer.")
        sections_json = json.dumps(plan, indent=2, ensure_ascii=False)
        last_error: Optional[Exception] = None
        for _ in range(SECTIONED_WRITER_ATTEMPTS):
            prediction = self.predictor(question=question, sections_json=sections_json)
            try:
                output = parse_json_payload(prediction.sections_output, WriterOutputSchema)
            except ValueError as exc:
                last_error = exc
                continue
            return assemble_sectioned_draft(plan, output, outline, papers, units, open_gaps, evidence, left_out)
        raise ValueError(f"Sectioned writer returned unusable JSON {SECTIONED_WRITER_ATTEMPTS} times: {last_error}")


class ResearchPipeline:
    def __init__(
        self,
        settings: Settings,
        search_agent: Optional[SearchAgent] = None,
        gap_phraser: Optional[GapPhraser] = None,
        writer_agent: Optional[WriterAgent] = None,
        citation_verification_agent: Optional[CitationVerificationAgent] = None,
        artifact_store: Optional[QdrantArtifactStore] = None,
        outline_builder: Optional[OutlineBuilder] = None,
        unit_extractor: Optional[UnitExtractor] = None,
        sectioned_writer_agent: Optional[SectionedWriterAgent] = None,
    ) -> None:
        self.settings = settings
        self.unit_extractor = unit_extractor or extract_paper_units
        self.outline_builder = outline_builder or (build_outline if settings.outline_enabled else None)
        self.embedder = EmbeddingService(settings)
        self.search_agent = search_agent or SearchAgent(
            settings.semantic_scholar_api_key, settings=settings, embedder=self.embedder
        )
        self.gap_phraser = gap_phraser or GapPhraser()
        self.writer_agent = writer_agent or WriterAgent()
        self.sectioned_writer_agent = sectioned_writer_agent or SectionedWriterAgent()
        self.citation_verification_agent = citation_verification_agent or CitationVerificationAgent(embedder=self.embedder)
        self.artifact_store = artifact_store or QdrantArtifactStore(settings.qdrant_url, embedder=self.embedder)

    async def run(
        self,
        report_id: str,
        question: str,
        status: StatusCallback,
        console_log: bool = True,
        pipeline_mode: Literal["full", "flat"] = "full",
    ) -> ResearchReport:
        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=self.settings.pipeline_log_dir,
            console_output=console_log,
        )
        logger.start_pipeline()
        current_agent = "Pipeline"

        try:
            with dspy_context(self.settings):
                await status(StatusEvent(event="queued", message="Research request accepted.", report_id=report_id))

                # --- [1/6] SearchAgent ---
                current_agent = "SearchAgent"
                logger.start_agent("SearchAgent", 1, 6, inputs={"question": question, "limit": PAPER_LIMIT})
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SearchAgent",
                        message="Searching Semantic Scholar and arXiv.",
                        report_id=report_id,
                    )
                )
                search_results: SearchResults = await self.search_agent.run(question, limit=PAPER_LIMIT)
                papers = search_results.papers
                warnings = list(search_results.warnings)
                query_plan = search_results.query_plan
                if query_plan is not None:
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message="Search queries: " + " | ".join(query_plan.queries),
                            report_id=report_id,
                            data={"query_plan": query_plan.model_dump()},
                        )
                    )
                for warning in search_results.warnings:
                    logger.log_warning("SearchAgent", warning)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message=warning,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "SearchAgent",
                    1,
                    6,
                    outputs={
                        "total_papers": len(papers),
                        "sources": {
                            "semantic_scholar": sum(1 for p in papers if p.source == "semantic_scholar"),
                            "arxiv": sum(1 for p in papers if p.source == "arxiv"),
                        },
                        "warnings": search_results.warnings,
                        "query_plan": query_plan.model_dump() if query_plan else None,
                        "papers": papers,
                    },
                    summary_msg=f"Collected {len(papers)} unique papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SearchAgent",
                        message=f"Collected {len(papers)} unique papers.",
                        report_id=report_id,
                        data={"paper_count": len(papers), "warnings": search_results.warnings},
                    )
                )

                # --- [2/6] ExtractionAgent ---
                current_agent = "ExtractionAgent"
                logger.start_agent(
                    "ExtractionAgent",
                    2,
                    7,
                    inputs={
                        "question": question,
                        "papers_count": len(papers),
                        "papers": [{"id": p.id, "title": p.title} for p in papers],
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="ExtractionAgent",
                        message="Extracting structured findings from abstracts.",
                        report_id=report_id,
                    )
                )
                units: list[SentenceUnit] = []
                for index, paper in enumerate(papers, start=1):
                    paper_start = time.time()
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="ExtractionAgent",
                            message=f"Processing abstract {index}/{len(papers)}.",
                            report_id=report_id,
                            data={"paper_title": paper.title, "index": index, "total": len(papers)},
                        )
                    )
                    try:
                        paper_units, unit_warnings = await asyncio.to_thread(self.unit_extractor, paper, self.settings)
                        units.extend(paper_units)
                        for unit_warning in unit_warnings:
                            warnings.append(f"Paper {paper.id}: {unit_warning}")
                            logger.log_warning("ExtractionAgent", warnings[-1])
                        logger.log_paper_extraction(index, len(papers), paper, paper_units, time.time() - paper_start)
                    except Exception as exc:
                        warning = f"ExtractionAgent failed for paper {paper.id} ({paper.title}): {exc}"
                        warnings.append(warning)
                        logger.log_warning("ExtractionAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="ExtractionAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True, "paper_id": paper.id},
                            )
                        )

                logger.end_agent(
                    "ExtractionAgent",
                    2,
                    6,
                    outputs={
                        "total_units": len(units),
                        "units_by_role": {
                            rtype.value: sum(1 for u in units if u.role == rtype) for rtype in RhetoricalType
                        },
                        "fallback_units": sum(1 for u in units if u.fallback),
                        "units": units,
                    },
                    summary_msg=f"Extracted {len(units)} sentence units from {len(papers)} papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="ExtractionAgent",
                        message=f"Extracted {len(units)} sentence units across {len(papers)} papers.",
                        report_id=report_id,
                    )
                )

                concepts: list[CanonicalConcept] = []
                if pipeline_mode == "flat":
                    # --- [Baseline-Flat Mode: 0% Graph Components] ---
                    logger.log_warning("Pipeline", "Running in Baseline-Flat mode: skipping the concept graph.")
                else:
                    # --- [3/6] Concept graph over sentence units (P3, DEC-ARCH-24); paper relations come from the grid ---
                    current_agent = "ConceptAlignmentAgent"
                    logger.start_agent(
                        "ConceptAlignmentAgent",
                        3,
                        6,
                        inputs={"units_count": len(units), "papers_count": len(papers)},
                    )
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="ConceptAlignmentAgent",
                            message="Building the LLM concept graph over sentence units.",
                            report_id=report_id,
                        )
                    )
                    units_by_paper: dict[str, list[SentenceUnit]] = {}
                    for unit in units:
                        units_by_paper.setdefault(unit.paper_id, []).append(unit)
                    if units:
                        graph = await asyncio.to_thread(build_concept_graph, units_by_paper, self.settings)
                        units, concepts = graph.units, graph.concepts
                        for graph_warning in graph.warnings:
                            warnings.append(graph_warning)
                            logger.log_warning("ConceptAlignmentAgent", graph_warning)
                    logger.end_agent(
                        "ConceptAlignmentAgent",
                        3,
                        6,
                        outputs={"concepts_count": len(concepts), "concepts": concepts},
                        summary_msg=f"Resolved {len(concepts)} concepts",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="ConceptAlignmentAgent",
                            message=f"Resolved {len(concepts)} concepts.",
                            report_id=report_id,
                            data={"concept_count": len(concepts)},
                        )
                    )

                # --- [4/6] OutlineAgent (DEC-ARCH-11; VERA only, skipped in Baseline-Flat mode) ---
                outline: Optional[Outline] = None
                if pipeline_mode == "full" and self.outline_builder is not None:
                    current_agent = "OutlineAgent"
                    logger.start_agent("OutlineAgent", 4, 6, inputs={"question": question, "papers_count": len(papers)})
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="OutlineAgent",
                            message="Planning the intent-driven outline and assigning papers to sections.",
                            report_id=report_id,
                        )
                    )
                    try:
                        outline = await self.outline_builder(question, papers, self.settings)
                    except Exception as exc:  # no outline: the flat writer runs instead, so degrade to a warning
                        warning = f"Outline generation failed: {exc}"
                        warnings.append(warning)
                        logger.log_warning("OutlineAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="OutlineAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True},
                            )
                        )
                    if outline is not None:
                        for outline_warning in outline.warnings:
                            warnings.append(outline_warning)
                            logger.log_warning("OutlineAgent", outline_warning)
                    logger.end_agent(
                        "OutlineAgent",
                        4,
                        6,
                        outputs={"outline": outline},
                        summary_msg=(
                            f"Outline with {len(outline.sections)} sections" if outline else "Outline unavailable"
                        ),
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="OutlineAgent",
                            message=(
                                f"Outline with {len(outline.sections)} sections." if outline else "Outline unavailable."
                            ),
                            report_id=report_id,
                            data=outline.diagnostics if outline else {},
                        )
                    )

                # --- [5/6] SynthesisAgent ---
                current_agent = "SynthesisAgent"
                logger.start_agent(
                    "SynthesisAgent",
                    5,
                    6,
                    inputs={
                        "question": question,
                        "units_count": len(units),
                        "concepts_count": len(concepts),
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SynthesisAgent",
                        message="Building the Method x Task coverage grid and grounded gaps.",
                        report_id=report_id,
                    )
                )
                grid_gaps, grid_stats = build_coverage_grid(
                    units, concepts, self.settings.coverage_gap_limit
                )
                grid_summary = (
                    f"Coverage grid: {grid_stats.methods} methods, {grid_stats.tasks} tasks, "
                    f"{grid_stats.filled_cells} filled cells, {grid_stats.gaps_found} grounded gaps."
                )
                await status(
                    StatusEvent(
                        event="agent_progress",
                        agent="SynthesisAgent",
                        message=grid_summary,
                        report_id=report_id,
                        data=grid_stats.as_dict(),
                    )
                )
                if not grid_stats.gaps_found:
                    warnings.append(f"{grid_summary} No gap sentence will be written.")
                    logger.log_warning("SynthesisAgent", warnings[-1])
                synthesis = SynthesisOutput(
                    open_gaps=[
                        OpenGapCandidate(
                            text=self.gap_phraser(gap),
                            method_concept_id=gap.method_concept_id,
                            task_concept_id=gap.task_concept_id,
                        )
                        for gap in grid_gaps
                    ]
                )
                # Grid gaps carry no concept_id, so this filter passes them through; it is kept as a no-op
                # safety net (the grid already applies the ancestor rule).
                synthesis, removed_gap_texts = filter_valid_open_gaps(synthesis, concepts)
                for removed_text in removed_gap_texts:
                    warning = f"Rejected fake open_gap covered by a more specific concept: {removed_text}"
                    warnings.append(warning)
                    logger.log_warning("SynthesisAgent", warning)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SynthesisAgent",
                            message=warning,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "SynthesisAgent",
                    5,
                    6,
                    outputs={
                        "synthesis": synthesis,
                        "removed_fake_gaps": removed_gap_texts,
                        "coverage_grid": grid_stats.as_dict(),
                    },
                    summary_msg=f"Identified {len(synthesis.open_gaps)} open gaps",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SynthesisAgent",
                        message="Synthesis completed.",
                        report_id=report_id,
                    )
                )

                # --- [6/6] WriterAgent ---
                current_agent = "WriterAgent"
                logger.start_agent(
                    "WriterAgent",
                    6,
                    6,
                    inputs={
                        "question": question,
                        "units_count": len(units),
                        "open_gaps_count": len(synthesis.open_gaps),
                        "papers_count": len(papers),
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="WriterAgent",
                        message="Drafting related work section.",
                        report_id=report_id,
                    )
                )
                draft: Optional[RelatedWorkDraft] = None
                if outline is not None:
                    # P10: one paragraph per outline section; falls back to the flat writer, with a warning, when the
                    # sectioned call cannot produce a usable answer.
                    try:
                        draft = self.sectioned_writer_agent(
                            question,
                            outline,
                            papers,
                            units,
                            concepts,
                            synthesis.open_gaps,
                            relations=paper_relations(units, concepts),
                            evidence=self.settings.writer_evidence,
                            sentences_per_paper=self.settings.writer_sentences_per_paper,
                        )
                    except Exception as exc:
                        warning = f"Sectioned writer failed, using the flat writer: {exc}"
                        warnings.append(warning)
                        logger.log_warning("WriterAgent", warning)
                if draft is None:
                    draft = self.writer_agent(question, units_to_claims(units), synthesis.open_gaps, papers)
                for flag in draft.citation_flags:
                    warnings.append(flag)
                    logger.log_warning("WriterAgent", flag)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="WriterAgent",
                            message=flag,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "WriterAgent",
                    6,
                    6,
                    outputs={
                        "markdown": draft.markdown,
                        "citation_flags": draft.citation_flags,
                        "diagnostics": draft.diagnostics,
                    },
                    summary_msg="Related work draft completed",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="WriterAgent",
                        message="Related work draft completed.",
                        report_id=report_id,
                    )
                )

                # --- [Temporarily Disabled] CitationVerificationAgent ---
                citation_verification = None

                # --- Assembly & Persistence ---
                current_agent = "Persistence"
                report = ResearchReport(
                    id=report_id,
                    question=question,
                    papers=papers,
                    units=units,
                    concepts=concepts,
                    citation_verification=citation_verification,
                    outline=outline,
                    synthesis=synthesis,
                    related_work_markdown=draft.markdown,
                    writer_trace=draft.sentences,
                    writer_diagnostics=draft.diagnostics,
                    warnings=warnings,
                    references=[
                        ReportReference(
                            label=f"R{index}",
                            paper_id=paper.id,
                            title=paper.title,
                            source=paper.source,
                            year=paper.year,
                            url=paper.url,
                        )
                        for index, paper in enumerate(papers, start=1)
                    ],
                )
                try:
                    await self.artifact_store.store_papers(report.id, papers, units_to_claims(units))
                    await self.artifact_store.store_report(report)
                except Exception as exc:
                    persistence_warn = f"Artifact persistence warning: {exc}"
                    warnings.append(persistence_warn)
                    logger.log_warning("QdrantArtifactStore", persistence_warn)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="QdrantArtifactStore",
                            message=persistence_warn,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )

                await status(
                    StatusEvent(
                        event="done",
                        message="Research pipeline finished.",
                        report_id=report_id,
                        data={"report": report.model_dump(mode="json")},
                    )
                )
                logger.end_pipeline(report=report, success=True)
                return report

        except Exception as exc:
            logger.log_error(current_agent, exc)
            logger.end_pipeline(success=False, error_msg=str(exc))
            raise
