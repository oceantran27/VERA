"""
Tests for VERA CLI and File I/O operations.
"""

import asyncio
import json

from vera.cli import build_parser, handle_synthesize


def test_cli_parser():
    parser = build_parser()

    # run command
    args = parser.parse_args(["run", "--query", "Test Query", "--output", "out.json"])
    assert args.command == "run"
    assert args.query == "Test Query"
    assert args.output == "out.json"

    # discover command
    args = parser.parse_args(["discover", "-q", "Test Query", "-n", "5"])
    assert args.command == "discover"
    assert args.query == "Test Query"
    assert args.max_papers == 5

    # synthesize command
    args = parser.parse_args(["synthesize", "-i", "papers.json", "-o", "synth.json"])
    assert args.command == "synthesize"
    assert args.input == "papers.json"

    # verify command
    args = parser.parse_args(["verify", "-i", "synth.json", "-o", "verif.json"])
    assert args.command == "verify"
    assert args.input == "synth.json"


def test_cli_synthesize_file_io(tmp_path):
    papers_data = {
        "papers": [
            {
                "paper_doi": "10.1000/test1",
                "title": "Test Paper 1",
                "abstract": "This is test abstract 1 with significant findings.",
            }
        ]
    }
    in_file = tmp_path / "papers.json"
    in_file.write_text(json.dumps(papers_data), encoding="utf-8")
    out_file = tmp_path / "synth.json"

    parser = build_parser()
    args = parser.parse_args(["synthesize", "-i", str(in_file), "-o", str(out_file)])

    code = asyncio.run(handle_synthesize(args))
    assert code == 0
    assert out_file.exists()
