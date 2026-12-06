"""The VERA Core pipeline for one question (DEC-ARCH-33): `ResearchPipeline.run` calls the steps in order and reports each
step as an SSE event and a log entry.

Besides the orchestration this module holds the Write assembly: `write_group_plan_draft` runs the group writer and
`assemble_sectioned_draft` turns its sentences into the Markdown draft with citation checks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from typing import Any, Awaitable, Callable, Optional

os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tempfile.gettempdir(), "vera-dspy-cache"))

import numpy  # Must be imported before dspy to prevent lazy_import circular dependency

from app.config import Settings, get_settings
from app.embeddings import EmbeddingService
from app.llm import complete_text, dspy_context, parse_json_payload
from app.models import (
    GROUP_PLAN_SINGLE,
    AspectEvidence,
    QueryFrame,
    GroupPlanDraft,
    Outline,
    Paper,
    RelatedWorkDraft,
    ReportEdge,
    ReportReference,
    ResearchReport,
    SearchResults,
    SentenceUnit,
    StatusEvent,
    SynthesisOutput,
    WriterOutputSchema,
    WriterSentence,
)
from app.services.edge_plan import (
    CLUSTER_POINT,
    CLUSTER_POINT_NO_RELATION,
    EDGE_PROMPT_VERSION,
    FLAT_POINT_NO_RELATION,
    cluster_planner,
    edge_planner,
    flat_planner,
    report_edges,
)
from app.services.group_plan import (
    GROUP_WRITER_PROMPT,
    WRITER_VARIANTS,
    GroupPlanner,
    assign_sections,
    build_unit_cards,
    fold_group_output,
    group_writer_plan,
    plan_group_items,
    writer_prompt,
)
from app.services.frame_steps import FrameBuilder, direct_answer, frame_for_pipeline, smooth_presentation
from app.services.outline import OutlineBuilder, build_cluster_outline
from app.services.query_frame import aspects_of_item, build_presentation
from app.services.query_frame_prompts import A_PROMPT_VERSION
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.search import PAPER_LIMIT, SearchAgent
from app.services.sentence_units import sentences_as_units
from app.store import SQLiteReportStore
from app.utils.sentence_tokenizer import extract_citation_labels
from app.vector_store import QdrantArtifactStore

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]
GroupPlanWriter = Callable[..., RelatedWorkDraft]
SECTIONED_WRITER_ATTEMPTS = 2


def _extract_citation_labels(text: str) -> list[str]:
    return extract_citation_labels(text)


def _flag_untraceable_citations(markdown: str, label_to_paper_id: dict[str, str], valid_paper_ids: set[str]) -> list[str]:
    body = markdown.split("## References", 1)[0]
    flags: list[str] = []
    for label in dict.fromkeys(_extract_citation_labels(body)):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None or paper_id not in valid_paper_ids:
            flags.append(f"Citation [{label}] does not trace to any valid paper in this run.")
    return flags


def order_papers_in_section(paper_ids: list[str], papers_by_id: dict[str, Paper]) -> list[str]:
    def key(paper_id: str) -> tuple[int, str]:
        year = papers_by_id[paper_id].year
        return (year if year is not None else 10**9, paper_id)

    return sorted(paper_ids, key=key)


def assemble_sectioned_draft(
    plan: list[dict],
    output: WriterOutputSchema,
    outline: Optional[Outline],
    papers: list[Paper],
    units: list[SentenceUnit],
    evidence: str = "units",
    left_out: Optional[list[str]] = None,
    unit_int_map: Optional[dict[str, str]] = None,
) -> RelatedWorkDraft:
    """Deterministic post-processing of the writer answer: assembles the Markdown, records the trace and counts leakage.

    `plan` lists the sections in order. For every section the answered sentences are cleaned, the `[Rn]` labels they cite are
    read, and three things are checked and only flagged, never repaired: a label that belongs to another section (leakage),
    a unit id the writer lists that does not belong to a cited paper, and a cited label that has no paper. The result holds
    the Markdown with a reference list of the cited papers, the per-sentence trace (`WriterSentence`) and the statistics.
    `unit_int_map` turns the numbers the model saw into real unit ids.
    """
    label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    members_of = {section.name: set(section.paper_ids) for section in (outline.sections if outline else [])}
    unit_ids_by_paper: dict[str, set[str]] = {}
    for unit in units:
        unit_ids_by_paper.setdefault(unit.paper_id, set()).add(unit.unit_id)
    answered = {}  # first answer per section name: a repeated section of the model is ignored
    for section in output.sections:
        answered.setdefault(section.name, section.sentences)

    flags: list[str] = []
    trace: list[WriterSentence] = []
    blocks: list[str] = []
    cited_labels: set[str] = set()
    counters = {"sentences": 0, "citations": 0, "leaked": 0, "without_units": 0}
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
        sentences_per_section[name] = len(raw)
        texts: list[str] = []
        for sentence in raw:
            text = " ".join(sentence.text.split())
            labels = list(dict.fromkeys(_extract_citation_labels(text)))
            counters["sentences"] += 1
            for label in labels:
                paper_id = label_to_paper_id.get(label)
                cited_labels.add(label)
                counters["citations"] += 1
                if paper_id is None:
                    continue
                if paper_id in members_of.get(name, set()):
                    continue
                counters["leaked"] += 1
                homes = [section.name for section in (outline.sections if outline else []) if paper_id in section.paper_ids]
                flags.append(
                    f"Leakage: [{label}] is cited in section '{name}' but belongs to "
                    f"{', '.join(repr(home) for home in homes) if homes else 'no section'}."
                )
            raw_unit_ids = list(dict.fromkeys(sentence.unit_ids))  # drop repeats, keep the writer's order
            resolved_unit_ids: list[str] = []
            if unit_int_map:
                for uid in raw_unit_ids:
                    uid_str = str(uid)
                    resolved_unit_ids.append(unit_int_map.get(uid_str, uid_str))
            else:
                resolved_unit_ids = [str(uid) for uid in raw_unit_ids]

            if evidence == "units":  # every unit the writer lists must belong to one of the papers the sentence cites
                cited_papers = [label_to_paper_id[l] for l in labels if l in label_to_paper_id]
                if labels and not resolved_unit_ids:
                    counters["without_units"] += 1
                for unit_id in resolved_unit_ids:
                    if not any(unit_id in unit_ids_by_paper.get(p, set()) for p in cited_papers):
                        flags.append(
                            f"Section '{name}' lists unit id '{unit_id}' that does not belong to a cited paper."
                        )
            trace.append(WriterSentence(section=name, text=text, unit_ids=resolved_unit_ids, relation=sentence.relation))
            texts.append(text)
        if texts:
            blocks.append(f"## {name}\n\n" + " ".join(texts))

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
        "citation_density": citations / counters["sentences"] if counters["sentences"] else 0.0,
        "sentences_without_units": counters["without_units"],
        "missing_sections": missing_sections,
        "papers_without_units": list(left_out or []),
    }
    return RelatedWorkDraft(markdown=markdown, citation_flags=flags, sentences=trace, diagnostics=diagnostics)


def write_group_plan_draft(
    question: str,
    outline: Optional[Outline],
    papers: list[Paper],
    units: list[SentenceUnit],
    settings: Optional[Settings] = None,
    planner: Optional[GroupPlanner] = None,
    writer: Optional[Callable[[str], str]] = None,
    edge_log: Optional[list[dict]] = None,
    matrix: Optional[list[AspectEvidence]] = None,  # DEC-ARCH-37: aspect-evidence matrix of the arm vera (use_frame)
    writer_variant: str = "v9",  # DEC-EVAL-36: writer prompt variant of the arms without edges (`writer_prompt` in group_plan.py)
) -> RelatedWorkDraft:
    """Write: write the related-work section from the groups of the plan (DEC-ARCH-36).

    1. The `planner` (by default the edge planner, Relate) gives the groups; `plan_group_items` validates them and adds one
       single-paper item for every paper that is in no group.
    2. The items are placed in their sections (`assign_sections`) and shown to the model as a JSON plan.
    3. One model call writes one sentence per item (`GROUP_WRITER_PROMPT`; with `matrix`, the prompt that also carries
       the aspect hint of the arm vera). The answer is parsed, folded back onto the items and assembled by
       `assemble_sectioned_draft`; the diagnostics record the prompt versions and the group statistics.
    `writer` replaces the model call in tests and benchmark runs.
    """
    settings = settings or get_settings()
    papers_by_id = {paper.id: paper for paper in papers}
    order = order_papers_in_section([paper.id for paper in papers], papers_by_id)
    paper_rank = {paper_id: position for position, paper_id in enumerate(order)}
    if edge_log is None:
        edge_log = []
    if planner is None:
        if outline is not None:
            planner = edge_planner(papers, outline, settings, cache_path=settings.edge_plan_cache_path, log=edge_log)
        else:
            planner = lambda _question, _cards: GroupPlanDraft(groups=[])
    items, cards, int_map, paper_of_number, plan_warnings = plan_group_items(
        question, papers, units, settings, settings.writer_sentences_per_paper, paper_rank, planner, outline
    )
    ordered = assign_sections(items, outline, paper_rank)
    item_aspects = {item.item_id: aspects_of_item(matrix, item.paper_ids) for _, item in ordered} if matrix else None
    writer_plan = group_writer_plan(ordered, papers, cards, paper_of_number, outline, item_aspects)
    prompt_text, prompt_version = writer_prompt(writer_variant, aspect=bool(matrix))
    prompt = prompt_text.replace("<<QUESTION>>", question).replace("<<PLAN>>", json.dumps(writer_plan, indent=2, ensure_ascii=False))
    write = writer or (lambda text: complete_text(settings, text))
    # Papers with no unit (an empty abstract) cannot be cited by a unit; they are reported in the diagnostics.
    left_out = [paper.id for paper in papers if paper.id not in {unit.paper_id for unit in units}]
    last_error: Optional[Exception] = None
    for _ in range(SECTIONED_WRITER_ATTEMPTS):  # an unusable JSON answer is asked again; the same prompt, temperature 0 or not
        try:
            output = parse_json_payload(write(prompt), WriterOutputSchema)
        except ValueError as exc:
            last_error = exc
            continue
        # Map the answered items back to their sections and flag every rule the writer broke (a member not cited, a split).
        folded, section_plan, group_flags = fold_group_output(output, ordered, papers)
        draft = assemble_sectioned_draft(
            section_plan, folded, outline, papers, units, "units", left_out, int_map
        )
        draft.citation_flags.extend(plan_warnings + group_flags)
        label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
        draft.diagnostics.update(
            {
                **(
                    {"edge_plan_prompt_version": EDGE_PROMPT_VERSION, "edge_plan": edge_log}
                    if edge_log
                    else {}
                ),
                "group_writer_prompt_version": prompt_version,
                **({"item_aspects": {k: v for k, v in item_aspects.items() if v}} if item_aspects else {}),
                "group_plan": [
                    {
                        "item_id": item.item_id,
                        "kind": item.kind,
                        "point": item.point,
                        "papers": [label_of[p] for p in item.paper_ids],
                    }
                    for _, item in ordered
                ],
                "groups": sum(item.kind != GROUP_PLAN_SINGLE for _, item in ordered),
                "single_sentences": sum(item.kind == GROUP_PLAN_SINGLE for _, item in ordered),
                "group_flags": len(group_flags),
                "group_members_omitted": sum(flag.startswith("Group member omitted") for flag in group_flags),
                "group_splits": sum(flag.startswith("Group split") for flag in group_flags),
            }
        )
        return draft
    raise ValueError(f"Group-plan writer returned unusable JSON {SECTIONED_WRITER_ATTEMPTS} times: {last_error}")


# --- Small helpers of `ResearchPipeline.run`: every agent step opens and closes the same way (a log line and an SSE event) ---

async def _agent_started(logger: PipelineExecutionLogger, status: StatusCallback, report_id: str, agent: str, step: int, total: int, inputs: dict, message: str) -> None:
    """Log the start of an agent and send the `agent_started` event."""
    logger.start_agent(agent, step, total, inputs=inputs)
    await status(StatusEvent(event="agent_started", agent=agent, message=message, report_id=report_id))


async def _agent_completed(
    logger: PipelineExecutionLogger, status: StatusCallback, report_id: str, agent: str, step: int, total: int,
    outputs: dict, summary: str, message: str, data: Optional[dict] = None,
) -> None:
    """Log the end of an agent and send the `agent_completed` event; `data` is left out of the event when it is None."""
    logger.end_agent(agent, step, total, outputs=outputs, summary_msg=summary)
    extra = {} if data is None else {"data": data}
    await status(StatusEvent(event="agent_completed", agent=agent, message=message, report_id=report_id, **extra))


async def _warn(logger: PipelineExecutionLogger, status: StatusCallback, report_id: str, agent: str, message: str) -> None:
    """Log a warning and send it to the client as an `agent_progress` event marked `warning`."""
    logger.log_warning(agent, message)
    await status(StatusEvent(event="agent_progress", agent=agent, message=message, report_id=report_id, data={"warning": True}))


def _assemble_report(
    report_id: str, question: str, papers: list[Paper], units: list[SentenceUnit], outline: Optional[Outline], edges: list[ReportEdge],
    query_frame: Optional[QueryFrame], aspect_matrix: list[AspectEvidence], draft: RelatedWorkDraft, warnings: list[str],
) -> ResearchReport:
    """Build the saved report from the outputs of the steps. The reference label of a paper is `R{n}` by its position in `papers`
    (the same numbering the writer used), so the references match the `[Rn]` labels of the text. The presentation layer is
    built by code from the finished report, only when the query frame was run (DEC-ARCH-37)."""
    references = [
        ReportReference(label=f"R{index}", paper_id=paper.id, title=paper.title, source=paper.source, year=paper.year, url=paper.url)
        for index, paper in enumerate(papers, start=1)
    ]
    report = ResearchReport(
        id=report_id,
        question=question,
        papers=papers,
        units=units,
        outline=outline,
        edges=edges,
        query_frame=query_frame,
        aspect_matrix=aspect_matrix,
        synthesis=SynthesisOutput(open_gaps=[]),  # always empty by design, see SynthesisOutput in models.py
        related_work_markdown=draft.markdown,
        writer_trace=draft.sentences,
        writer_diagnostics=draft.diagnostics,
        warnings=warnings,
        references=references,
    )
    if query_frame:
        report.presentation = build_presentation(report)
    return report



class ResearchPipeline:
    """The VERA Core pipeline for one question (DEC-ARCH-33). The flags select an arm: `use_edges=False` is vera-noedges,
    `use_outline=False` is vera-nograph, `use_frame=False` is the five-step configuration vera-noframe. Steps can be replaced for tests and benchmark runs."""

    def __init__(
        self,
        settings: Settings,
        search_agent: Optional[SearchAgent] = None,
        artifact_store: Optional[QdrantArtifactStore] = None,
        outline_builder: Optional[OutlineBuilder] = None,
        group_plan_writer: Optional[GroupPlanWriter] = None,
        report_store: Optional[SQLiteReportStore] = None,
        use_edges: bool = True,  # False = arm vera-noedges: each cluster is one group, no edge call
        use_outline: bool = True,  # False (with use_edges=False) = arm vera-nograph: no outline, papers cut into chunks
        use_frame: bool = False,  # True = arm vera (DEC-ARCH-37, DEC-ARCH-39): query frame Q and aspect matrix A between Segment and Cluster
        frame_builder: Optional[FrameBuilder] = None,
        writer_variant: str = "v9",  # DEC-EVAL-36: writer prompt of the arm without edges ("other-a", the writer of vera-noedges); "v9" is the writer of every other arm
    ) -> None:
        """Choose the arm by the flags and build the services; every service can be passed in to replace it (tests, benchmark runs)."""
        self.settings = settings
        self.use_edges = use_edges
        self.use_outline = use_outline
        self.use_frame = use_frame
        if writer_variant not in WRITER_VARIANTS:
            raise ValueError(f"unknown writer variant '{writer_variant}'; expected one of {WRITER_VARIANTS}")
        self.writer_variant = writer_variant
        self.frame_builder = frame_builder or frame_for_pipeline
        self.group_plan_writer = group_plan_writer or write_group_plan_draft
        self.outline_builder = outline_builder or (
            build_cluster_outline if settings.outline_enabled and use_outline else None
        )
        if not use_outline:
            self.outline_builder = None
        self.embedder = EmbeddingService(settings)
        self.search_agent = search_agent or SearchAgent(
            settings.semantic_scholar_api_key, settings=settings, embedder=self.embedder
        )
        self.artifact_store = artifact_store or QdrantArtifactStore(settings.qdrant_url, embedder=self.embedder)
        self.report_store = report_store or SQLiteReportStore(settings.report_db_path)

    async def _build_outline(
        self, question: str, papers: list[Paper], units: list[SentenceUnit], query_frame: Optional[QueryFrame],
        warnings: list[str], logger: PipelineExecutionLogger,
    ) -> Optional[Outline]:
        """Cluster: group the papers into outline sections. A failure is not fatal: it becomes a warning and the writer gets no outline."""
        try:
            outline = await self.outline_builder(
                question, papers, units, self.settings,
                **({"aspects": [a.label for a in query_frame.aspects]} if query_frame else {}),
            )
        except Exception as exc:
            outline_fail_msg = f"Cluster failed ({exc}); proceeding with default section."
            warnings.append(outline_fail_msg)
            logger.log_warning("Cluster", outline_fail_msg)
            return None
        for outline_warning in outline.warnings:
            warnings.append(outline_warning)
            logger.log_warning("Cluster", outline_warning)
        return outline

    async def _add_presentation_texts(self, report: ResearchReport, logger: PipelineExecutionLogger, status: StatusCallback) -> None:
        """Arm vera (DEC-ARCH-39): the two model texts of the presentation layer, smoothing `s2` then the direct answer `d5`.
        Both are reading aids with no verified claim (DEC-ARCH-37); a failure is a warning of the report, never an error of the
        run, because the sections, the edges and the cited sentences do not depend on them."""
        if report.presentation is None or report.outline is None:
            return
        cache_path = self.settings.frame_cache_path
        try:
            smoothed = await asyncio.to_thread(smooth_presentation, report, self.settings, cache_path)
            report.presentation.smoothed = smoothed
            report.presentation.direct_answer = await asyncio.to_thread(direct_answer, report, self.settings, cache_path, None, smoothed)
        except Exception as exc:
            text = f"Presentation texts (smoothing, direct answer) failed: {exc}"
            report.warnings.append(text)
            await _warn(logger, status, report.id, "Present", text)

    async def _plan_edges(
        self, question: str, papers: list[Paper], units: list[SentenceUnit], outline: Optional[Outline]
    ) -> tuple[Optional[GroupPlanner], list[dict], list[ReportEdge]]:
        """Relate: decide how the writer forms its groups. Returns the planner for the writer step, the edge log and the saved edges.

        - no outline (arm vera-nograph): papers are cut into chunks by code (`flat_planner`), no call;
        - outline but no edges (arm vera-noedges): each cluster is one group (`cluster_planner`), no call;
        - otherwise one model call per cluster returns relation edges, which code validates and turns into groups.
        """
        edge_log: list[dict] = []
        edges: list[ReportEdge] = []
        planner: Optional[GroupPlanner] = None
        if not self.use_outline:
            planner = flat_planner(FLAT_POINT_NO_RELATION if self.writer_variant != "v9" else CLUSTER_POINT)
        elif outline is not None and not self.use_edges:
            planner = cluster_planner(CLUSTER_POINT_NO_RELATION if self.writer_variant != "v9" else CLUSTER_POINT)
        elif outline is not None:
            edge_plan = edge_planner(papers, outline, self.settings, cache_path=self.settings.edge_plan_cache_path, log=edge_log)
            # The edge calls run here, not inside the writer step. The cards are built exactly as the writer step builds them
            # (same papers, units and outline), so the draft is the one the writer step would have asked for.
            cards, int_map, _ = build_unit_cards(papers, units, outline)
            if len(cards) >= 2:  # with fewer, the writer step raises its own error
                edge_draft = await asyncio.to_thread(edge_plan, question, cards)
                planner = lambda _question, _cards: edge_draft  # noqa: E731
                edges = report_edges(edge_log, int_map)
        return planner, edge_log, edges

    async def _search_step(
        self, report_id: str, question: str, status: StatusCallback, logger: PipelineExecutionLogger, total: int,
    ) -> tuple[list[Paper], list[str]]:
        """Search: find and deduplicate the papers. Returns the papers and the warnings of the step."""
        await _agent_started(logger, status, report_id, "Search", 1, total, {"question": question, "limit": PAPER_LIMIT}, "Searching Semantic Scholar and arXiv.")
        search_results: SearchResults = await self.search_agent.run(question, limit=PAPER_LIMIT)
        papers = search_results.papers
        query_plan = search_results.query_plan
        if query_plan is not None:
            await status(
                StatusEvent(
                    event="agent_progress",
                    agent="Search",
                    message="Search queries: " + " | ".join(query_plan.queries),
                    report_id=report_id,
                    data={"query_plan": query_plan.model_dump()},
                )
            )
        for warning in search_results.warnings:
            await _warn(logger, status, report_id, "Search", warning)
        await _agent_completed(
            logger, status, report_id, "Search", 1, total,
            outputs={"total_papers": len(papers), "papers": papers},
            summary=f"Collected {len(papers)} unique papers",
            message=f"Collected {len(papers)} unique papers.",
            data={"paper_count": len(papers), "warnings": search_results.warnings},
        )
        return papers, list(search_results.warnings)

    async def _segment_step(
        self, report_id: str, papers: list[Paper], saved_extraction: Optional[tuple[list[SentenceUnit], Any]],
        status: StatusCallback, logger: PipelineExecutionLogger, total: int,
    ) -> list[SentenceUnit]:
        """Segment: one evidence unit per original abstract sentence (no LLM). The benchmark arms may pass saved units instead."""
        await _agent_started(logger, status, report_id, "Segment", 2, total, {"papers_count": len(papers)}, "Extracting evidence units directly from abstract sentences.")
        if saved_extraction is not None:
            units = list(saved_extraction[0])
        else:
            units = [unit for paper in papers for unit in sentences_as_units(paper.id, paper.abstract or "")]
        await _agent_completed(
            logger, status, report_id, "Segment", 2, total,
            outputs={"total_units": len(units), "units": units},
            summary=f"Extracted {len(units)} units from {len(papers)} papers",
            message=f"Extracted {len(units)} sentence units across {len(papers)} papers.",
        )
        return units

    async def _frame_step(
        self, report_id: str, question: str, papers: list[Paper], units: list[SentenceUnit], warnings: list[str],
        status: StatusCallback, logger: PipelineExecutionLogger, number: int, total: int,
    ) -> tuple[QueryFrame, list[AspectEvidence]]:
        """Frame (arm vera only): the aspects of the query and the aspect-evidence matrix. Frame warnings are added to `warnings`."""
        await _agent_started(
            logger, status, report_id, "Frame", number, total, {"question": question, "units_count": len(units)},
            "Extracting the aspects of the query and linking them to abstract sentences.",
        )
        query_frame, aspect_matrix = await asyncio.to_thread(self.frame_builder, question, units, papers, self.settings)
        for frame_warning in query_frame.warnings:
            warnings.append(frame_warning)
            logger.log_warning("Frame", frame_warning)
        not_found = [row.aspect for row in aspect_matrix if not row.found]
        aspect_labels = [a.label for a in query_frame.aspects]
        await _agent_completed(
            logger, status, report_id, "Frame", number, total,
            outputs={"aspects": aspect_labels, "not_found": not_found},
            summary=f"{len(query_frame.aspects)} aspects, {len(not_found)} not found in the abstracts",
            message=f"{len(query_frame.aspects)} aspects; {len(not_found)} not stated in the abstracts.",
            data={"aspects": aspect_labels, "not_found": not_found},
        )
        return query_frame, aspect_matrix

    async def _cluster_step(
        self, report_id: str, question: str, papers: list[Paper], units: list[SentenceUnit], query_frame: Optional[QueryFrame],
        warnings: list[str], status: StatusCallback, logger: PipelineExecutionLogger, number: int, total: int,
    ) -> Optional[Outline]:
        """Cluster: Louvain clusters of the papers, named by one LLM call. Returns None when the outline fails (a warning)."""
        await _agent_started(
            logger, status, report_id, "Cluster", number, total, {"question": question, "papers_count": len(papers)},
            "Grouping papers into outline sections via community detection.",
        )
        outline = await self._build_outline(question, papers, units, query_frame, warnings, logger)
        await _agent_completed(
            logger, status, report_id, "Cluster", number, total,
            outputs={"outline": outline},
            summary=f"Outline with {len(outline.sections)} sections" if outline else "Outline unavailable",
            message=f"Outline with {len(outline.sections)} sections." if outline else "Outline unavailable.",
            data=outline.diagnostics if outline else {},
        )
        return outline

    async def _relate_step(
        self, report_id: str, question: str, papers: list[Paper], units: list[SentenceUnit], outline: Optional[Outline],
        status: StatusCallback, logger: PipelineExecutionLogger, number: int, total: int,
    ) -> tuple[Optional[GroupPlanner], list[dict], list[ReportEdge]]:
        """Relate: relation edges inside each cluster. The arms without edges or without outline skip the model calls."""
        await _agent_started(
            logger, status, report_id, "Relate", number, total,
            {"question": question, "papers_count": len(papers), "outline_sections": len(outline.sections) if outline else 0},
            "Discovering cross-paper relation edges within outline clusters.",
        )
        planner, edge_log, edges = await self._plan_edges(question, papers, units, outline)
        edges_found = sum(record["edges"] for record in edge_log if record["section"] is not None)
        clusters_called = sum(record["section"] is not None for record in edge_log)
        await _agent_completed(
            logger, status, report_id, "Relate", number, total,
            outputs={"edge_log": edge_log},
            summary=f"{edges_found} edges kept over {clusters_called} clusters" if self.use_edges else ("Outline and edges skipped (vera-nograph)" if not self.use_outline else "Edge discovery skipped (vera-noedges)"),
            message=f"Relation edges: {edges_found} kept over {clusters_called} clusters." if self.use_edges else ("Outline and edge discovery skipped: papers are cut into chunks." if not self.use_outline else "Edge discovery skipped: each cluster is one group."),
            data={"edge_plan": edge_log},
        )
        return planner, edge_log, edges

    async def _write_step(
        self, report_id: str, question: str, papers: list[Paper], units: list[SentenceUnit], outline: Optional[Outline],
        planner: Optional[GroupPlanner], edge_log: list[dict], query_frame: Optional[QueryFrame], aspect_matrix: list[AspectEvidence],
        warnings: list[str], status: StatusCallback, logger: PipelineExecutionLogger, number: int, total: int,
    ) -> RelatedWorkDraft:
        """Write: one sentence per group, every claim traced to its units. Citation flags are added to `warnings`."""
        await _agent_started(
            logger, status, report_id, "Write", number, total,
            {"question": question, "units_count": len(units), "papers_count": len(papers)},
            "Synthesizing multi-paper related work section.",
        )
        draft: RelatedWorkDraft = await asyncio.to_thread(
            self.group_plan_writer,
            question,
            outline,
            papers,
            units,
            settings=self.settings,
            planner=planner,
            edge_log=edge_log,
            **({"matrix": aspect_matrix} if query_frame else {}),
            **({"writer_variant": self.writer_variant} if self.writer_variant != "v9" else {}),
        )
        if query_frame:
            draft.diagnostics["frame_prompt_versions"] = {"q": query_frame.prompt_version, "a": A_PROMPT_VERSION}
        if not self.use_outline:
            draft.diagnostics["planner"] = "flat-groups"  # marks the vera-nograph arm in the saved report
        elif not self.use_edges:
            draft.diagnostics["planner"] = "cluster-groups"  # marks the vera-noedges arm in the saved report
        for flag in draft.citation_flags:
            warnings.append(flag)
            await _warn(logger, status, report_id, "Write", flag)
        await _agent_completed(
            logger, status, report_id, "Write", number, total,
            outputs={"markdown": draft.markdown, "citation_flags": draft.citation_flags, "diagnostics": draft.diagnostics},
            summary="Related work draft completed",
            message="Related work draft completed.",
        )
        return draft

    async def _present_step(
        self, report: ResearchReport, status: StatusCallback, logger: PipelineExecutionLogger, total: int,
    ) -> None:
        """Present (arm vera only): smoothing and direct answer, reading aids with no verified claim (DEC-ARCH-37, DEC-ARCH-39)."""
        await _agent_started(
            logger, status, report.id, "Present", total, total, {"edges": len(report.edges)},
            "Writing the smoothed texts and the direct answer.",
        )
        await self._add_presentation_texts(report, logger, status)
        shown = report.presentation
        await _agent_completed(
            logger, status, report.id, "Present", total, total,
            outputs={"smoothed": len(shown.smoothed) if shown else 0, "direct_answer": bool(shown and shown.direct_answer)},
            summary="Presentation texts written",
            message="Presentation texts written (reading aids, no citations).",
        )

    async def _persist(
        self, report: ResearchReport, papers: list[Paper], warnings: list[str], status: StatusCallback, logger: PipelineExecutionLogger,
    ) -> None:
        """Persistence: the vector store is optional (a failure is a warning); the SQLite report is the result of the run (a failure is raised)."""
        try:
            await self.artifact_store.store_papers(report.id, papers)
            await self.artifact_store.store_report(report)
        except Exception as exc:
            persistence_warn = f"Artifact persistence warning: {exc}"
            warnings.append(persistence_warn)
            await _warn(logger, status, report.id, "QdrantArtifactStore", persistence_warn)

        if self.report_store is not None:
            try:
                self.report_store.save(report)
            except Exception as exc:
                logger.log_error("SQLiteReportStore", exc)
                raise

    async def run(
        self,
        report_id: str,
        question: str,
        status: StatusCallback,
        console_log: bool = True,
        saved_extraction: Optional[tuple[list[SentenceUnit], Any]] = None,  # used by run_benchmark_pipeline.py (arms on saved units)
    ) -> ResearchReport:
        """Run VERA Core on one question and return the saved report (DEC-ARCH-33).

        Order of the steps: Search, Segment, [Frame, arm vera only], Cluster, Relate,
        Write, then assembly, Present (arm vera only) and persistence. Each step logs its start and end and sends an SSE event
        (`status`). `current_agent` names the step that was running when an error is raised, for the log.
        """
        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=self.settings.pipeline_log_dir,
            console_output=console_log,
        )
        logger.start_pipeline()
        current_agent = "Pipeline"
        total = 7 if self.use_frame else 5  # Frame and Present are the two steps of the main configuration; the numbering of every other arm is unchanged
        shift = 1 if self.use_frame else 0  # Frame comes before Cluster, Relate and Write
        query_frame: Optional[QueryFrame] = None
        aspect_matrix: list[AspectEvidence] = []

        try:
            with dspy_context(self.settings):
                await status(StatusEvent(event="queued", message="Research request accepted.", report_id=report_id))

                current_agent = "Search"
                papers, warnings = await self._search_step(report_id, question, status, logger, total)
                current_agent = "Segment"
                units = await self._segment_step(report_id, papers, saved_extraction, status, logger, total)
                if self.use_frame:
                    current_agent = "Frame"
                    query_frame, aspect_matrix = await self._frame_step(report_id, question, papers, units, warnings, status, logger, 3, total)
                outline: Optional[Outline] = None
                if self.outline_builder is not None:
                    current_agent = "Cluster"
                    outline = await self._cluster_step(
                        report_id, question, papers, units, query_frame, warnings, status, logger, 3 + shift, total,
                    )
                current_agent = "Relate"
                planner, edge_log, edges = await self._relate_step(
                    report_id, question, papers, units, outline, status, logger, 4 + shift, total,
                )
                current_agent = "Write"
                draft = await self._write_step(
                    report_id, question, papers, units, outline, planner, edge_log, query_frame, aspect_matrix,
                    warnings, status, logger, 5 + shift, total,
                )

                current_agent = "Persistence"
                report = _assemble_report(report_id, question, papers, units, outline, edges, query_frame, aspect_matrix, draft, warnings)
                if query_frame:
                    current_agent = "Present"
                    await self._present_step(report, status, logger, total)
                    current_agent = "Persistence"
                await self._persist(report, papers, warnings, status, logger)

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
