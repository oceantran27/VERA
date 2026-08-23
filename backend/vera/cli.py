"""
Command-Line Interface (CLI) for VERA.
Supports standalone and sequential subcommands for research operations:
- run: End-to-end claim verification pipeline
- discover: Layer 1 paper retrieval and ranking
- synthesize: Layer 2 clustering, extraction, and narrative generation
- verify: Layer 3 bibliographic check, entailment judging, and audit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera.config import settings
from vera.discovery import DiscoveryService
from vera.pipeline import PipelineService
from vera.schemas import PaperInputSchema, ProcessContext
from vera.synthesis import SynthesisService
from vera.verification import VerificationService

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vera.cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vera",
        description="VERA: Evidence-Based Scientific Claim Verification System CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: run (End-to-End Pipeline)
    run_parser = subparsers.add_parser(
        "run", help="Execute the complete end-to-end VERA pipeline"
    )
    run_parser.add_argument(
        "--query", "-q", type=str, help="Research question / claim string"
    )
    run_parser.add_argument(
        "--input-file",
        "-i",
        type=str,
        help="Path to text or JSON file containing query",
    )
    run_parser.add_argument(
        "--max-papers",
        "-n",
        type=int,
        default=3,
        help="Max papers to retrieve and rank (default: 3)",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/report.json",
        help="Output file path (default: outputs/report.json)",
    )

    # Command: discover (Layer 1)
    disc_parser = subparsers.add_parser(
        "discover", help="Execute Layer 1 literature discovery"
    )
    disc_parser.add_argument(
        "--query", "-q", type=str, required=True, help="Research question string"
    )
    disc_parser.add_argument(
        "--max-papers",
        "-n",
        type=int,
        default=3,
        help="Max papers to retrieve (default: 3)",
    )
    disc_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/discovery.json",
        help="Output JSON path",
    )

    # Command: synthesize (Layer 2)
    synth_parser = subparsers.add_parser(
        "synthesize", help="Execute Layer 2 cross-paper synthesis"
    )
    synth_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSON containing papers list",
    )
    synth_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/synthesis.json",
        help="Output synthesis JSON path",
    )

    # Command: verify (Layer 3)
    verif_parser = subparsers.add_parser(
        "verify", help="Execute Layer 3 claim verification"
    )
    verif_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSON containing synthesis response or narrative sentences",
    )
    verif_parser.add_argument(
        "--papers",
        "-p",
        type=str,
        help="Path to input JSON containing source papers mapping (optional if included in input)",
    )
    verif_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="outputs/verification.json",
        help="Output verification JSON path",
    )

    return parser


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
            query = parsed.get("query") or parsed.get("research_question") or content
        except Exception:
            query = content

    if not query:
        print(
            "Error: Either --query or --input-file must be provided.", file=sys.stderr
        )
        return 1

    print(f"\n[VERA] Starting end-to-end research run for query: '{query}'...")
    pipeline = PipelineService()
    result = await pipeline.run(
        query=query,
        max_papers=args.max_papers,
        output_path=args.output,
    )
    print(f"[VERA] Pipeline completed successfully. Output saved to {args.output}")
    return 0


async def handle_discover(args: argparse.Namespace) -> int:
    print(
        f"\n[VERA Discovery] Searching literature for: '{args.query}' (max {args.max_papers} papers)..."
    )
    service = DiscoveryService()
    res = await service.run(research_question=args.query, max_papers=args.max_papers)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(
        f"[VERA Discovery] Found {len(res.papers)} papers. Results saved to {args.output}"
    )
    return 0


async def handle_synthesize(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Extract paper list from raw list or DiscoveryRunResponse payload
    raw_papers = (
        data.get("papers") if isinstance(data, dict) and "papers" in data else data
    )
    if not isinstance(raw_papers, list):
        print(
            "Error: Input JSON must contain a list of papers under 'papers' or as top-level array.",
            file=sys.stderr,
        )
        return 1

    paper_inputs = []
    for idx, p in enumerate(raw_papers, start=1):
        paper_inputs.append(
            PaperInputSchema(
                paper_doi=p.get("paper_doi") or p.get("doi") or f"10.0000/paper.{idx}",
                title=p.get("title", "Untitled"),
                abstract=p.get("abstract"),
                published_date=p.get("published_date"),
                citation_count=p.get("citation_count", 0),
                rank_position=p.get("rank_position", idx),
                relevance_score=p.get("relevance_score", 0.0),
            )
        )

    print(f"\n[VERA Synthesis] Synthesizing {len(paper_inputs)} papers...")
    service = SynthesisService()
    res = await service.run(papers=paper_inputs)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(
        f"[VERA Synthesis] Synthesis completed. Generated {len(res.narrative.sentences)} sentences. Saved to {args.output}"
    )
    return 0


async def handle_verify(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' does not exist.", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Extract narrative sentences
    narrative_data = data.get("narrative", {}) if isinstance(data, dict) else {}
    raw_sentences = (
        narrative_data.get("sentences", [])
        if isinstance(narrative_data, dict)
        else data.get("sentences", [])
    )

    # Extract context mapping
    papers_map: Dict[str, Dict[str, Any]] = {}
    p_id_map: Dict[str, str] = {}

    if args.papers and Path(args.papers).exists():
        with open(args.papers, "r", encoding="utf-8") as pf:
            pdata = json.load(pf)
            plist = pdata.get("papers", pdata) if isinstance(pdata, dict) else pdata
            for idx, p in enumerate(plist, start=1):
                doi = p.get("doi") or p.get("paper_doi") or f"10.0000/paper.{idx}"
                p_id_map[f"P{idx}"] = doi
                papers_map[doi] = p

    process_context = ProcessContext(
        process_id="CLI-VERIFY",
        p_id_to_doi_map=p_id_map,
        doi_to_paper_map=papers_map,
    )

    print(f"\n[VERA Verification] Verifying claims from synthesis input...")
    service = VerificationService()
    res = await service.run(
        process_context=process_context,
        narrative_sentences=raw_sentences,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(
        f"[VERA Verification] Verification completed for {len(res.claims)} claims. Saved to {args.output}"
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
        elif args.command == "discover":
            exit_code = loop.run_until_complete(handle_discover(args))
        elif args.command == "synthesize":
            exit_code = loop.run_until_complete(handle_synthesize(args))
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
