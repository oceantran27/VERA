"""
End-to-end pipeline runner for VERA.
Coordinates Layer 1 (Discovery) -> Layer 2 (Synthesis) -> Layer 3 (Verification)
and produces structured JSON reports and Markdown summaries.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

from vera.discovery import DiscoveryService
from vera.embeddings import EmbeddingClient
from vera.llm import LLMClient
from vera.schemas import (
    PaperInputSchema,
    PipelineRunResult,
    PipelineRunStatus,
    ProcessContext,
)
from vera.synthesis import SynthesisService
from vera.verification import VerificationService

logger = logging.getLogger(__name__)


class PipelineService:
    """
    End-to-End Scientific Claim Verification Pipeline Orchestrator.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.discovery_service = DiscoveryService(
            llm_client=self.llm_client,
            embedding_client=self.embedding_client,
        )
        self.synthesis_service = SynthesisService(
            llm_client=self.llm_client,
            embedding_client=self.embedding_client,
        )
        self.verification_service = VerificationService(
            llm_client=self.llm_client,
            embedding_client=self.embedding_client,
        )

    async def run(
        self,
        query: str,
        max_papers: int = 3,
        output_path: Optional[str] = None,
    ) -> PipelineRunResult:
        """
        Execute full pipeline: Discovery -> Synthesis -> Verification.
        """
        run_id = f"RUN-{uuid4().hex[:8].upper()}"
        start_time = datetime.now(timezone.utc)

        # 1. Layer 1: Discovery
        logger.info(f"[{run_id}] Stage 1: Starting Discovery for '{query}'...")
        discovery_res = await self.discovery_service.run(
            research_question=query,
            max_papers=max_papers,
        )
        logger.info(
            f"[{run_id}] Stage 1: Discovery finished with {len(discovery_res.papers)} papers."
        )

        # Convert discovery papers to PaperInputSchema
        paper_inputs = [
            PaperInputSchema(
                paper_doi=p.doi,
                title=p.title,
                abstract=p.abstract,
                published_date=p.published_date,
                citation_count=p.citation_count,
                rank_position=idx,
                relevance_score=p.relevance_score,
            )
            for idx, p in enumerate(discovery_res.papers, start=1)
        ]

        # 2. Layer 2: Synthesis
        logger.info(
            f"[{run_id}] Stage 2: Starting Synthesis across {len(paper_inputs)} papers..."
        )
        synthesis_res = await self.synthesis_service.run(papers=paper_inputs)
        logger.info(
            f"[{run_id}] Stage 2: Synthesis produced {len(synthesis_res.narrative.sentences)} narrative sentences."
        )

        # 3. Layer 3: Verification
        logger.info(f"[{run_id}] Stage 3: Starting Verification...")
        p_id_map = {
            f"P{idx}": p.paper_doi for idx, p in enumerate(paper_inputs, start=1)
        }
        doi_map = {
            p.paper_doi: {
                "title": p.title,
                "abstract": p.abstract,
                "published_date": p.published_date,
            }
            for p in paper_inputs
        }
        process_context = ProcessContext(
            process_id=run_id,
            p_id_to_doi_map=p_id_map,
            doi_to_paper_map=doi_map,
        )

        verification_res = await self.verification_service.run(
            process_context=process_context,
            narrative_sentences=synthesis_res.narrative.sentences,
            section_relink_map=synthesis_res.section_relink_map,
            comparison_table=synthesis_res.comparison_table,
        )
        logger.info(
            f"[{run_id}] Stage 3: Verification evaluated {len(verification_res.claims)} claims."
        )

        completed_time = datetime.now(timezone.utc)
        pipeline_result = PipelineRunResult(
            run_id=run_id,
            query=query,
            status=PipelineRunStatus.COMPLETED,
            discovery=discovery_res,
            synthesis=synthesis_res,
            verification=verification_res,
            created_at=start_time,
            completed_at=completed_time,
        )

        # Save to output file if specified
        if output_path:
            self.save_result(pipeline_result, output_path)

        return pipeline_result

    def save_result(self, result: PipelineRunResult, output_path: str) -> None:
        """
        Save result to file as JSON and/or Markdown based on file extension.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        json_path = path if path.suffix == ".json" else path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(mode="json"), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved pipeline JSON result to {json_path}")

        # Also generate Markdown report
        md_path = path.with_suffix(".md")
        md_content = self.generate_markdown_report(result)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        logger.info(f"Saved pipeline Markdown report to {md_path}")

    def generate_markdown_report(self, result: PipelineRunResult) -> str:
        """
        Generate a human-readable Markdown summary report.
        """
        lines = [
            f"# VERA Research Report: {result.query}",
            f"\n- **Run ID:** `{result.run_id}`",
            f"- **Timestamp:** {result.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"- **Status:** `{result.status}`\n",
            "---",
            "\n## 1. Discovered Literature\n",
        ]

        for p in result.discovery.papers:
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
                "\n## 2. Synthesized Literature Review\n",
            ]
        )

        for sec in result.synthesis.narrative.sections:
            lines.append(f"### {sec.get('section_title', 'Thematic Section')}")
            sec_sents = [
                s.text
                for s in result.synthesis.narrative.sentences
                if s.section_title == sec.get("section_title")
            ]
            lines.append(" ".join(sec_sents) if sec_sents else sec.get("summary", ""))
            lines.append("")

        lines.extend(
            [
                "---",
                "\n## 3. Claim Verification & Audit\n",
                "| Claim | Verdict | Confidence | Evidence Snippet | Explanation |",
                "|---|---|---|---|---|",
            ]
        )

        for claim in result.verification.claims:
            snippet = (
                (claim.evidence_snippet or "").replace("\n", " ")[:80] + "..."
                if claim.evidence_snippet
                else "N/A"
            )
            explanation = (claim.explanation or "").replace("\n", " ")
            lines.append(
                f"| {claim.claim_text} | **{claim.label}** | {claim.confidence:.2f} | {snippet} | {explanation} |"
            )

        return "\n".join(lines)
