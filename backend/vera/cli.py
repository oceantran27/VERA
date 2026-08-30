"""
Command-Line Interface (CLI) for VERA Multi-Agent Architecture.
Supports standalone and sequential agent subcommands:
- run: End-to-end research review pipeline
- search (alias discover): SearchAgent literature discovery and ranking
- extract: ExtractionAgent structured abstract extraction
- synthesize: SynthesisAgent thematic clustering and cross-paper synthesis
- write: WriterAgent academic Related Work drafting
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera.agents.extraction_agent import ExtractionAgent
from vera.agents.search_agent import SearchAgent
from vera.agents.synthesis_agent import SynthesisAgent
from vera.agents.verification_agent import VerificationAgent
from vera.agents.writer_agent import WriterAgent
from vera.config import settings
from vera.pipeline import PipelineService
from vera.schemas import (
    Paper,
    PaperExtraction,
    RelatedWorkDraft,
    ReportReference,
    SynthesisOutput,
    VerificationReport,
)

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vera.cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vera",
        description="VERA: Multi-Agent Scientific Literature Synthesis System CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: run (End-to-End Multi-Agent Pipeline)
    run_parser = subparsers.add_parser(
        "run", help="Execute the complete multi-agent VERA pipeline"
    )
    run_parser.add_argument(
        "--query", "-q", type=str, help="Research question / topic string"
    )
    run_parser.add_argument(
        "--input-file",
        "-i",
        type=str,
        help="Path to text or JSON file containing research question",
    )
    run_parser.add_argument(
        "--max-papers",
        "-n",
        type=int,
        default=5,
        help="Max papers to retrieve and rank (default: 5)",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/report.json",
        help="Output file path (default: outputs/report.json)",
    )

    # Command: search (SearchAgent, alias: discover)
    for cmd in ["search", "discover"]:
        s_parser = subparsers.add_parser(
            cmd, help="Execute SearchAgent literature discovery and ranking"
        )
        s_parser.add_argument(
            "--query", "-q", type=str, required=True, help="Research question string"
        )
        s_parser.add_argument(
            "--max-papers",
            "-n",
            type=int,
            default=5,
            help="Max papers to retrieve (default: 5)",
        )
        s_parser.add_argument(
            "--output",
            "-o",
            type=str,
            default="outputs/papers.json",
            help="Output JSON path",
        )

    # Command: extract (ExtractionAgent)
    ext_parser = subparsers.add_parser(
        "extract", help="Execute ExtractionAgent structured abstract extraction"
    )
    ext_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSON containing papers list (or SearchResults payload)",
    )
    ext_parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Scientific literature summary",
        help="Research question context for extraction",
    )
    ext_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/extractions.json",
        help="Output extractions JSON path",
    )

    # Command: synthesize (SynthesisAgent)
    synth_parser = subparsers.add_parser(
        "synthesize", help="Execute SynthesisAgent clustering and synthesis"
    )
    synth_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSON containing extractions (or papers)",
    )
    synth_parser.add_argument(
        "--papers",
        "-p",
        type=str,
        help="Optional path to input papers JSON (if not embedded in input)",
    )
    synth_parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Scientific literature synthesis",
        help="Research question context",
    )
    synth_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/synthesis.json",
        help="Output synthesis JSON path",
    )

    # Command: write (WriterAgent)
    write_parser = subparsers.add_parser(
        "write", help="Execute WriterAgent Related Work drafting"
    )
    write_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSON containing synthesis output",
    )
    write_parser.add_argument(
        "--papers",
        "-p",
        type=str,
        required=True,
        help="Path to input JSON containing papers list for bibliography mapping",
    )
    write_parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Scientific literature review",
        help="Research question context",
    )
    write_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/related_work.md",
        help="Output markdown file path",
    )

    # Command: verify (VerificationAgent)
    verify_parser = subparsers.add_parser(
        "verify", help="Execute VerificationAgent scientific claim verification"
    )
    verify_parser.add_argument(
        "--draft",
        "-d",
        type=str,
        help="Path to input markdown file containing Related Work draft (or JSON report)",
    )
    verify_parser.add_argument(
        "--input",
        "-i",
        type=str,
        help="Alias for --draft (or path to full research report JSON)",
    )
    verify_parser.add_argument(
        "--papers",
        "-p",
        type=str,
        help="Path to input papers JSON (optional if input is full report JSON)",
    )
    verify_parser.add_argument(
        "--extractions",
        "-e",
        type=str,
        help="Optional path to structured extractions JSON",
    )
    verify_parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Scientific claim verification",
        help="Research question context",
    )
    verify_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/verification.json",
        help="Output verification report JSON path",
    )

    return parser


def _load_papers_from_payload(data: Any) -> List[Paper]:
    """Helper to parse a list of Paper objects from diverse JSON structures."""
    raw_list = data.get("papers", data) if isinstance(data, dict) else data
    if not isinstance(raw_list, list):
        return []
    papers = []
    for idx, item in enumerate(raw_list, start=1):
        if isinstance(item, dict):
            doi = item.get("doi") or item.get("paper_doi") or f"10.0000/paper.{idx}"
            p = Paper(
                id=str(item.get("id") or item.get("paper_id") or doi.replace("/", "_")),
                doi=doi,
                title=item.get("title", "Untitled"),
                abstract=item.get("abstract") or "",
                source=item.get("source", "semantic_scholar"),
                url=item.get("url") or item.get("entry_url"),
                year=item.get("year"),
                published_date=item.get("published_date"),
                authors=item.get("authors") or [],
                citation_count=item.get("citation_count", 0),
                relevance_score=item.get("relevance_score", 0.0),
                score_input_basis=item.get("score_input_basis", {}),
                matched_query_ids=item.get("matched_query_ids", []),
            )
            papers.append(p)
    return papers


async def handle_run(args: argparse.Namespace) -> int:
    query = args.query
    if not query and args.input_file:
        input_path = Path(args.input_file)
        if not input_path.exists():
            print(
                f"Error: Input file '{args.input_file}' does not exist.",
                file=sys.stderr,
            )
            return 1
        content = input_path.read_text(encoding="utf-8").strip()
        try:
            parsed = json.loads(content)
            query = parsed.get("query") or parsed.get("question") or content
        except Exception:
            query = content

    if not query:
        print(
            "Error: Either --query or --input-file must be provided.", file=sys.stderr
        )
        return 1

    print(f"\n[VERA] Starting multi-agent research run for: '{query}'...")
    pipeline = PipelineService()
    report = await pipeline.run(
        query=query,
        max_papers=args.max_papers,
        output_path=args.output,
    )
    print(f"[VERA] Pipeline completed successfully. Report saved to {args.output}")
    return 0


async def handle_search(args: argparse.Namespace) -> int:
    print(f"\n[VERA SearchAgent] Discovering literature for: '{args.query}'...")
    agent = SearchAgent()
    results = await agent.run(question=args.query, limit=args.max_papers)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(
        f"[VERA SearchAgent] Found {len(results.papers)} papers. Saved to {args.output}"
    )
    return 0


async def handle_extract(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    papers = _load_papers_from_payload(data)
    if not papers:
        print("Error: No papers found in input JSON.", file=sys.stderr)
        return 1

    print(f"\n[VERA ExtractionAgent] Extracting findings from {len(papers)} papers...")
    agent = ExtractionAgent()
    extractions: List[PaperExtraction] = [agent(args.query, p) for p in papers]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            [e.model_dump(mode="json") for e in extractions],
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"[VERA ExtractionAgent] Extracted {len(extractions)} summaries. Saved to {args.output}"
    )
    return 0


async def handle_synthesize(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Load extractions
    raw_extractions = data.get("extractions", data) if isinstance(data, dict) else data
    extractions = []
    if isinstance(raw_extractions, list):
        for item in raw_extractions:
            if isinstance(item, dict) and "claims" in item:
                extractions.append(PaperExtraction.model_validate(item))

    # Load papers
    papers = []
    if args.papers and Path(args.papers).exists():
        with open(args.papers, "r", encoding="utf-8") as pf:
            papers = _load_papers_from_payload(json.load(pf))
    elif isinstance(data, dict) and "papers" in data:
        papers = _load_papers_from_payload(data["papers"])

    print(
        f"\n[VERA SynthesisAgent] Synthesizing {len(extractions)} extractions across {len(papers)} papers..."
    )
    agent = SynthesisAgent()
    synthesis = agent(question=args.query, extractions=extractions, papers=papers)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(synthesis.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(f"[VERA SynthesisAgent] Synthesis completed. Saved to {args.output}")
    return 0


async def handle_write(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    papers_path = Path(args.papers)
    if not input_path.exists() or not papers_path.exists():
        print("Error: Input synthesis or papers file does not exist.", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        synth_data = json.load(f)
    with open(papers_path, "r", encoding="utf-8") as pf:
        papers_data = json.load(pf)

    synthesis = SynthesisOutput.model_validate(synth_data)
    papers = _load_papers_from_payload(papers_data)

    print(f"\n[VERA WriterAgent] Drafting Related Work for '{args.query}'...")
    agent = WriterAgent()
    draft = agent(question=args.query, synthesis=synthesis, papers=papers)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(draft.markdown, encoding="utf-8")

    print(f"[VERA WriterAgent] Draft completed. Saved to {args.output}")
    return 0


async def handle_verify(args: argparse.Namespace) -> int:
    draft_or_input = args.draft or args.input
    if not draft_or_input:
        print("Error: Either --draft or --input must be provided.", file=sys.stderr)
        return 1

    in_path = Path(draft_or_input)
    if not in_path.exists():
        print(f"Error: Input file '{draft_or_input}' does not exist.", file=sys.stderr)
        return 1

    draft_markdown = ""
    papers = []
    extractions = []
    references = []

    if in_path.suffix == ".json":
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            draft_markdown = data.get("related_work_markdown", "")
            papers = _load_papers_from_payload(data.get("papers", []))
            if "extractions" in data and isinstance(data["extractions"], list):
                extractions = [
                    PaperExtraction.model_validate(e)
                    for e in data["extractions"]
                    if isinstance(e, dict) and "claims" in e
                ]
            if "references" in data and isinstance(data["references"], list):
                references = [
                    ReportReference.model_validate(r)
                    for r in data["references"]
                    if isinstance(r, dict)
                ]
    else:
        draft_markdown = in_path.read_text(encoding="utf-8")

    if args.papers and Path(args.papers).exists():
        with open(args.papers, "r", encoding="utf-8") as pf:
            papers = _load_papers_from_payload(json.load(pf))

    if args.extractions and Path(args.extractions).exists():
        with open(args.extractions, "r", encoding="utf-8") as ef:
            e_data = json.load(ef)
            if isinstance(e_data, list):
                extractions = [
                    PaperExtraction.model_validate(e)
                    for e in e_data
                    if isinstance(e, dict) and "claims" in e
                ]

    if not references and papers:
        from vera.agents.writer_agent import build_report_references

        references = build_report_references(papers)

    if not draft_markdown:
        print("Error: No draft markdown found to verify.", file=sys.stderr)
        return 1

    print(
        f"\n[VERA VerificationAgent] Verifying claims in draft against {len(papers)} papers..."
    )
    from vera.agents.verification_agent import VerificationAgent

    agent = VerificationAgent()
    verification = agent(
        question=args.query,
        draft_markdown=draft_markdown,
        papers=papers,
        references=references,
        extractions=extractions,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(verification.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(
        f"[VERA VerificationAgent] Verification completed (Faithfulness Score: {verification.faithfulness_score}%). Saved to {args.output}"
    )
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    exit_code = 0
    try:
        if args.command == "run":
            exit_code = loop.run_until_complete(handle_run(args))
        elif args.command in ["search", "discover"]:
            exit_code = loop.run_until_complete(handle_search(args))
        elif args.command == "extract":
            exit_code = loop.run_until_complete(handle_extract(args))
        elif args.command == "synthesize":
            exit_code = loop.run_until_complete(handle_synthesize(args))
        elif args.command == "write":
            exit_code = loop.run_until_complete(handle_write(args))
        elif args.command == "verify":
            exit_code = loop.run_until_complete(handle_verify(args))
    except KeyboardInterrupt:
        print("\nAborted by user.")
        exit_code = 130
    except Exception as exc:
        print(f"\nExecution error: {exc}", file=sys.stderr)
        logger.exception("Uncaught CLI error")
        exit_code = 1
    finally:
        loop.close()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
