from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from typing import Any, Awaitable, Callable, Optional

os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tempfile.gettempdir(), "researchpilot-dspy-cache"))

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
from app.services.edge_plan import EDGE_PROMPT_VERSION, cluster_planner, edge_planner, flat_planner, report_edges
from app.services.group_plan import (
    GROUP_WRITER_PROMPT,
    GROUP_WRITER_PROMPT_ASPECT,
    GROUP_WRITER_PROMPT_ASPECT_VERSION,
    GROUP_WRITER_PROMPT_VERSION,
    GroupPlanner,
    assign_sections,
    build_unit_cards,
    fold_group_output,
    group_writer_plan,
    plan_group_items,
)
from app.services.frame_steps import FrameBuilder, frame_for_pipeline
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
    """Deterministic post-processing of the writer answer: assembles the markdown, records the sidecar and counts leakage."""
    label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    members_of = {section.name: set(section.paper_ids) for section in (outline.sections if outline else [])}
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
            raw_unit_ids = list(dict.fromkeys(sentence.unit_ids))
            resolved_unit_ids: list[str] = []
            if unit_int_map:
                for uid in raw_unit_ids:
                    uid_str = str(uid)
                    resolved_unit_ids.append(unit_int_map.get(uid_str, uid_str))
            else:
                resolved_unit_ids = [str(uid) for uid in raw_unit_ids]

            if evidence == "units":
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
    matrix: Optional[list[AspectEvidence]] = None,  # DEC-ARCH-37: aspect-evidence matrix of the arm vera-q
) -> RelatedWorkDraft:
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
    prompt = (GROUP_WRITER_PROMPT_ASPECT if matrix else GROUP_WRITER_PROMPT).replace("<<QUESTION>>", question).replace(
        "<<PLAN>>", json.dumps(writer_plan, indent=2, ensure_ascii=False)
    )
    write = writer or (lambda text: complete_text(settings, text))
    left_out = [paper.id for paper in papers if paper.id not in {unit.paper_id for unit in units}]
    last_error: Optional[Exception] = None
    for _ in range(SECTIONED_WRITER_ATTEMPTS):
        try:
            output = parse_json_payload(write(prompt), WriterOutputSchema)
        except ValueError as exc:
            last_error = exc
            continue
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
                "group_writer_prompt_version": GROUP_WRITER_PROMPT_ASPECT_VERSION if matrix else GROUP_WRITER_PROMPT_VERSION,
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


class ResearchPipeline:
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
        use_frame: bool = False,  # True = arm vera-q (DEC-ARCH-37): query frame Q and aspect matrix A between P1 and P2
        frame_builder: Optional[FrameBuilder] = None,
    ) -> None:
        self.settings = settings
        self.use_edges = use_edges
        self.use_outline = use_outline
        self.use_frame = use_frame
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

    async def run(
        self,
        report_id: str,
        question: str,
        status: StatusCallback,
        console_log: bool = True,
        saved_extraction: Optional[tuple[list[SentenceUnit], Any]] = None,  # used by run_benchmark_pipeline.py (arms on saved units)
    ) -> ResearchReport:
        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=self.settings.pipeline_log_dir,
            console_output=console_log,
        )
        logger.start_pipeline()
        current_agent = "Pipeline"
        total = 6 if self.use_frame else 5  # the frame step adds one agent; the numbering of every other arm is unchanged
        shift = total - 5
        query_frame: Optional[QueryFrame] = None
        aspect_matrix: list[AspectEvidence] = []

        try:
            with dspy_context(self.settings):
                await status(StatusEvent(event="queued", message="Research request accepted.", report_id=report_id))

                # --- [1/5] SearchAgent ---
                current_agent = "SearchAgent"
                logger.start_agent("SearchAgent", 1, total, inputs={"question": question, "limit": PAPER_LIMIT})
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
                    total,
                    outputs={"total_papers": len(papers), "papers": papers},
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

                # --- [2/5] UnitAgent (Original sentences as units, no LLM) ---
                current_agent = "UnitAgent"
                logger.start_agent("UnitAgent", 2, total, inputs={"papers_count": len(papers)})
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="UnitAgent",
                        message="Extracting evidence units directly from abstract sentences.",
                        report_id=report_id,
                    )
                )
                if saved_extraction is not None:
                    units = list(saved_extraction[0])
                else:
                    units = [unit for paper in papers for unit in sentences_as_units(paper.id, paper.abstract or "")]
                logger.end_agent(
                    "UnitAgent",
                    2,
                    total,
                    outputs={"total_units": len(units), "units": units},
                    summary_msg=f"Extracted {len(units)} units from {len(papers)} papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="UnitAgent",
                        message=f"Extracted {len(units)} sentence units across {len(papers)} papers.",
                        report_id=report_id,
                    )
                )

                # --- FrameAgent (arm vera-q only): aspects of the query and the aspect-evidence matrix ---
                if self.use_frame:
                    current_agent = "FrameAgent"
                    logger.start_agent("FrameAgent", 3, total, inputs={"question": question, "units_count": len(units)})
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="FrameAgent",
                            message="Extracting the aspects of the query and linking them to abstract sentences.",
                            report_id=report_id,
                        )
                    )
                    query_frame, aspect_matrix = await asyncio.to_thread(self.frame_builder, question, units, papers, self.settings)
                    for frame_warning in query_frame.warnings:
                        warnings.append(frame_warning)
                        logger.log_warning("FrameAgent", frame_warning)
                    not_found = [row.aspect for row in aspect_matrix if not row.found]
                    logger.end_agent(
                        "FrameAgent",
                        3,
                        total,
                        outputs={"aspects": [a.label for a in query_frame.aspects], "not_found": not_found},
                        summary_msg=f"{len(query_frame.aspects)} aspects, {len(not_found)} not found in the abstracts",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="FrameAgent",
                            message=f"{len(query_frame.aspects)} aspects; {len(not_found)} not stated in the abstracts.",
                            report_id=report_id,
                            data={"aspects": [a.label for a in query_frame.aspects], "not_found": not_found},
                        )
                    )

                # --- OutlineAgent (Louvain clustering & LLM naming) ---
                outline: Optional[Outline] = None
                if self.outline_builder is not None:
                    current_agent = "OutlineAgent"
                    logger.start_agent("OutlineAgent", 3 + shift, total, inputs={"question": question, "papers_count": len(papers)})
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="OutlineAgent",
                            message="Grouping papers into outline sections via community detection.",
                            report_id=report_id,
                        )
                    )
                    try:
                        outline = await self.outline_builder(
                            question, papers, units, self.settings,
                            **({"aspects": [a.label for a in query_frame.aspects]} if query_frame else {}),
                        )
                    except Exception as exc:
                        outline_fail_msg = f"OutlineAgent failed ({exc}); proceeding with default section."
                        warnings.append(outline_fail_msg)
                        logger.log_warning("OutlineAgent", outline_fail_msg)
                        outline = None
                    if outline is not None:
                        for outline_warning in outline.warnings:
                            warnings.append(outline_warning)
                            logger.log_warning("OutlineAgent", outline_warning)
                    logger.end_agent(
                        "OutlineAgent",
                        3 + shift,
                        total,
                        outputs={"outline": outline},
                        summary_msg=f"Outline with {len(outline.sections)} sections" if outline else "Outline unavailable",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="OutlineAgent",
                            message=f"Outline with {len(outline.sections)} sections." if outline else "Outline unavailable.",
                            report_id=report_id,
                            data=outline.diagnostics if outline else {},
                        )
                    )

                # --- [4/5] EdgeAgent (Cluster-scoped relation discovery) ---
                current_agent = "EdgeAgent"
                logger.start_agent(
                    "EdgeAgent",
                    4 + shift,
                    total,
                    inputs={"question": question, "papers_count": len(papers), "outline_sections": len(outline.sections) if outline else 0},
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="EdgeAgent",
                        message="Discovering cross-paper relation edges within outline clusters.",
                        report_id=report_id,
                    )
                )
                edge_log: list[dict] = []
                edges: list[ReportEdge] = []
                planner: Optional[GroupPlanner] = None
                if not self.use_outline:
                    planner = flat_planner()  # no outline and no edges: the papers are cut into chunks by code
                elif outline is not None and not self.use_edges:
                    planner = cluster_planner()  # no LLM call: the writer step builds the groups from the clusters
                elif outline is not None:
                    edge_plan = edge_planner(papers, outline, self.settings, cache_path=self.settings.edge_plan_cache_path, log=edge_log)
                    # The edge calls run here, not inside the writer step. The cards are built exactly as the writer step builds them
                    # (same papers, units and outline), so the draft is the one the writer step would have asked for.
                    cards, int_map, _ = build_unit_cards(papers, units, outline)
                    if len(cards) >= 2:  # with fewer, the writer step raises its own error
                        edge_draft = await asyncio.to_thread(edge_plan, question, cards)
                        planner = lambda _question, _cards: edge_draft  # noqa: E731
                        edges = report_edges(edge_log, int_map)
                edges_found = sum(record["edges"] for record in edge_log if record["section"] is not None)
                clusters_called = sum(record["section"] is not None for record in edge_log)
                logger.end_agent(
                    "EdgeAgent",
                    4 + shift,
                    total,
                    outputs={"edge_log": edge_log},
                    summary_msg=f"{edges_found} edges kept over {clusters_called} clusters" if self.use_edges else ("Outline and edges skipped (vera-nograph)" if not self.use_outline else "Edge discovery skipped (vera-noedges)"),
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="EdgeAgent",
                        message=f"Relation edges: {edges_found} kept over {clusters_called} clusters." if self.use_edges else ("Outline and edge discovery skipped: papers are cut into chunks." if not self.use_outline else "Edge discovery skipped: each cluster is one group."),
                        report_id=report_id,
                        data={"edge_plan": edge_log},
                    )
                )

                # --- [5/5] WriterAgent (Group synthesis & provenance tracing) ---
                current_agent = "WriterAgent"
                logger.start_agent(
                    "WriterAgent",
                    5 + shift,
                    total,
                    inputs={"question": question, "units_count": len(units), "papers_count": len(papers)},
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="WriterAgent",
                        message="Synthesizing multi-paper related work section.",
                        report_id=report_id,
                    )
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
                )
                if query_frame:
                    draft.diagnostics["frame_prompt_versions"] = {"q": query_frame.prompt_version, "a": A_PROMPT_VERSION}
                if not self.use_outline:
                    draft.diagnostics["planner"] = "flat-groups"  # marks the vera-nograph arm in the saved report
                elif not self.use_edges:
                    draft.diagnostics["planner"] = "cluster-groups"  # marks the vera-noedges arm in the saved report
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
                    5 + shift,
                    total,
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

                # --- Assembly & Persistence ---
                current_agent = "Persistence"
                references = [
                    ReportReference(
                        label=f"R{index}",
                        paper_id=paper.id,
                        title=paper.title,
                        source=paper.source,
                        year=paper.year,
                        url=paper.url,
                    )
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
                if query_frame:  # the presentation layer is built by code from the finished report (DEC-ARCH-37)
                    report.presentation = build_presentation(report)
                try:
                    await self.artifact_store.store_papers(report.id, papers)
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

                if self.report_store is not None:
                    try:
                        self.report_store.save(report)
                    except Exception as exc:
                        logger.log_error("SQLiteReportStore", exc)
                        raise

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
