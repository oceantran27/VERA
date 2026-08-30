"""
End-to-end multi-agent pipeline runner for VERA.
Coordinates SearchAgent -> ExtractionAgent -> SynthesisAgent -> WriterAgent -> VerificationAgent
and produces structured JSON reports and Markdown summaries with an evidence-grounded audit table.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

from vera.agents.extraction_agent import ExtractionAgent
from vera.agents.search_agent import SearchAgent
from vera.agents.synthesis_agent import SynthesisAgent
from vera.agents.verification_agent import VerificationAgent
from vera.agents.writer_agent import WriterAgent, build_report_references
from vera.config import Settings, settings
from vera.llm import dspy_context
from vera.schemas import (
    Paper,
    PaperExtraction,
    RelatedWorkDraft,
    ResearchReport,
    RunStatus,
    SearchResults,
    StatusEvent,
    SynthesisOutput,
    VerificationReport,
)

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]


async def default_status_callback(event: StatusEvent) -> None:
    """Default logger-based status callback."""
    agent_info = f"[{event.agent}] " if event.agent else ""
    logger.info(f"[Pipeline Event: {event.event}] {agent_info}{event.message}")


class PipelineService:
    """
    Multi-Agent Literature Review, Synthesis, and Claim Verification Orchestrator.
    """

    def __init__(
        self,
        settings_obj: Optional[Settings] = None,
        search_agent: Optional[SearchAgent] = None,
        extraction_agent: Optional[ExtractionAgent] = None,
        synthesis_agent: Optional[SynthesisAgent] = None,
        writer_agent: Optional[WriterAgent] = None,
        verification_agent: Optional[VerificationAgent] = None,
    ) -> None:
        self.settings = settings_obj or settings
        self.search_agent = search_agent or SearchAgent()
        self.extraction_agent = extraction_agent or ExtractionAgent()
        self.synthesis_agent = synthesis_agent or SynthesisAgent()
        self.writer_agent = writer_agent or WriterAgent()
        self.verification_agent = verification_agent or VerificationAgent()

    async def run(
        self,
        query: str,
        max_papers: int = 5,
        output_path: Optional[str] = None,
        status: Optional[StatusCallback] = None,
    ) -> ResearchReport:
        """
        Execute full multi-agent pipeline: Search -> Extract -> Synthesize -> Write -> Verify.
        """
        cb = status or default_status_callback
        report_id = f"REP-{uuid4().hex[:8].upper()}"
        start_time = datetime.now(timezone.utc)
        normalized_q = " ".join((query or "").split()).strip()

        with dspy_context(self.settings):
            await cb(
                StatusEvent(
                    event="queued",
                    message="Research pipeline initialized.",
                    report_id=report_id,
                )
            )

            # 1. SearchAgent
            await cb(
                StatusEvent(
                    event="agent_started",
                    agent="SearchAgent",
                    message=f"Searching literature for: '{normalized_q}'...",
                    report_id=report_id,
                )
            )
            search_results: SearchResults = await self.search_agent.run(
                question=normalized_q,
                limit=max_papers,
                status=cb,
            )
            papers = search_results.papers
            warnings = list(search_results.warnings)

            await cb(
                StatusEvent(
                    event="agent_completed",
                    agent="SearchAgent",
                    message=f"Collected {len(papers)} candidate papers.",
                    report_id=report_id,
                    data={"paper_count": len(papers), "warnings": warnings},
                )
            )

            # 2. ExtractionAgent
            await cb(
                StatusEvent(
                    event="agent_started",
                    agent="ExtractionAgent",
                    message=f"Extracting findings from {len(papers)} abstracts...",
                    report_id=report_id,
                )
            )
            extractions: List[PaperExtraction] = []
            for idx, paper in enumerate(papers, start=1):
                await cb(
                    StatusEvent(
                        event="agent_progress",
                        agent="ExtractionAgent",
                        message=f"Extracting {idx}/{len(papers)}: {paper.title[:50]}...",
                        report_id=report_id,
                        data={"index": idx, "total": len(papers), "paper_id": paper.id},
                    )
                )
                extraction = self.extraction_agent(normalized_q, paper)
                extractions.append(extraction)

            await cb(
                StatusEvent(
                    event="agent_completed",
                    agent="ExtractionAgent",
                    message=f"Structured extraction completed for {len(extractions)} papers.",
                    report_id=report_id,
                )
            )

            # 3. SynthesisAgent
            await cb(
                StatusEvent(
                    event="agent_started",
                    agent="SynthesisAgent",
                    message="Performing thematic clustering and cross-paper synthesis...",
                    report_id=report_id,
                )
            )
            synthesis: SynthesisOutput = self.synthesis_agent(
                question=normalized_q,
                extractions=extractions,
                papers=papers,
            )
            await cb(
                StatusEvent(
                    event="agent_completed",
                    agent="SynthesisAgent",
                    message=f"Cross-paper synthesis generated ({len(synthesis.clusters)} thematic clusters).",
                    report_id=report_id,
                )
            )

            # 4. WriterAgent
            await cb(
                StatusEvent(
                    event="agent_started",
                    agent="WriterAgent",
                    message="Drafting academic Related Work review...",
                    report_id=report_id,
                )
            )
            draft: RelatedWorkDraft = self.writer_agent(
                question=normalized_q,
                synthesis=synthesis,
                papers=papers,
            )
            await cb(
                StatusEvent(
                    event="agent_completed",
                    agent="WriterAgent",
                    message="Related Work section drafted successfully.",
                    report_id=report_id,
                )
            )

            # 5. VerificationAgent
            references = build_report_references(papers)
            await cb(
                StatusEvent(
                    event="agent_started",
                    agent="VerificationAgent",
                    message="Verifying drafted claims against literature and structured evidence...",
                    report_id=report_id,
                )
            )
            verification: VerificationReport = self.verification_agent(
                question=normalized_q,
                draft_markdown=draft.markdown,
                papers=papers,
                references=references,
                extractions=extractions,
            )
            await cb(
                StatusEvent(
                    event="agent_completed",
                    agent="VerificationAgent",
                    message=f"Claim verification finished (Faithfulness: {verification.faithfulness_score}%).",
                    report_id=report_id,
                    data={
                        "faithfulness_score": verification.faithfulness_score,
                        "total_claims": verification.total_claims,
                        "supported_claims": verification.supported_claims,
                        "warnings": len(verification.integrity_warnings),
                    },
                )
            )

            # 6. Build Final ResearchReport
            completed_time = datetime.now(timezone.utc)

            report = ResearchReport(
                id=report_id,
                question=normalized_q,
                papers=papers,
                extractions=extractions,
                synthesis=synthesis,
                related_work_markdown=draft.markdown,
                references=references,
                verification=verification,
                warnings=warnings,
                status=(
                    RunStatus.COMPLETED if papers else RunStatus.COMPLETED_WITH_WARNINGS
                ),
                created_at=start_time,
                completed_at=completed_time,
            )

            # Save to output file if requested
            if output_path:
                self.save_result(report, output_path)

            await cb(
                StatusEvent(
                    event="done",
                    message="Research pipeline finished.",
                    report_id=report_id,
                    data={
                        "report_id": report.id,
                        "paper_count": len(papers),
                        "faithfulness_score": verification.faithfulness_score,
                    },
                )
            )

            return report

    def save_result(self, report: ResearchReport, output_path: str) -> None:
        """
        Save result to file as JSON and Markdown.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        json_path = path if path.suffix == ".json" else path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.model_dump(mode="json"), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved pipeline JSON result to {json_path}")

        # Save Markdown
        md_path = path.with_suffix(".md")
        md_content = self.generate_markdown_report(report)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        logger.info(f"Saved pipeline Markdown report to {md_path}")

    def generate_markdown_report(self, report: ResearchReport) -> str:
        """
        Generate a human-readable Markdown summary report including verification audit.
        """
        lines = [
            f"# VERA Research Report: {report.question}",
            f"\n- **Report ID:** `{report.id}`",
            f"- **Created At:** {report.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"- **Status:** `{report.status}`\n",
            "---",
            "\n## 1. Discovered Literature\n",
        ]

        for p in report.papers:
            lines.append(f"### {p.title}")
            lines.append(f"- **DOI:** [{p.doi}](https://doi.org/{p.doi})")
            lines.append(
                f"- **Authors:** {', '.join(p.authors) if p.authors else 'N/A'}"
            )
            lines.append(f"- **Relevance Score:** `{p.relevance_score}`")
            lines.append(f"- **Abstract:** {p.abstract}\n")

        lines.extend(
            [
                "---",
                "\n## 2. Cross-Paper Synthesis\n",
                "### Consensus",
            ]
        )
        for c in report.synthesis.consensus:
            lines.append(f"- {c}")

        lines.append("\n### Contradictions")
        for c in report.synthesis.contradictions:
            lines.append(f"- {c}")

        lines.append("\n### Open Research Gaps")
        for g in report.synthesis.open_gaps:
            lines.append(f"- {g}")

        lines.extend(
            [
                "\n---",
                "\n## 3. Related Work Review\n",
                report.related_work_markdown,
            ]
        )

        # 4. Verification & Audit Section
        if report.verification:
            v = report.verification
            lines.extend(
                [
                    "\n---",
                    "\n## 4. Scientific Claim Verification & Audit View\n",
                    f"- **Faithfulness Score:** `{v.faithfulness_score}%` ({v.supported_claims}/{v.total_claims} claims supported)",
                ]
            )

            if v.integrity_warnings:
                lines.append("\n### ⚠️ Bibliographic Integrity Warnings")
                for w in v.integrity_warnings:
                    lines.append(f"- {w}")

            if v.conflict_flags:
                lines.append("\n### ⚠️ Cross-Paper Conflict Flags")
                for cf in v.conflict_flags:
                    lines.append(f"- {cf}")

            lines.extend(
                [
                    "\n### Claim Entailment Audit Table\n",
                    "| Claim | Cited Papers | Verdict | Confidence | Evidence Snippet | Explanation |",
                    "|---|---|---|---|---|---|",
                ]
            )

            for claim in v.claims:
                refs = (
                    ", ".join(f"[{r}]" for r in claim.cited_references)
                    if claim.cited_references
                    else "N/A"
                )
                snippet = (
                    claim.evidence_snippets[0].replace("\n", " ")[:90] + "..."
                    if claim.evidence_snippets
                    else "N/A"
                )
                exp = claim.explanation.replace("\n", " ")
                lines.append(
                    f"| {claim.claim_text} | {refs} | **{claim.label}** | `{claim.confidence:.2f}` | {snippet} | {exp} |"
                )

        return "\n".join(lines)


# Backward-compatible alias
ResearchPipeline = PipelineService
