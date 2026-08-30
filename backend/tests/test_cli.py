"""
Tests for VERA CLI and File I/O operations.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vera.cli import (
    build_parser,
    handle_extract,
    handle_run,
    handle_search,
    handle_synthesize,
    handle_write,
)
from vera.schemas import (
    PaperExtraction,
    RelatedWorkDraft,
    ResearchReport,
    SearchResults,
    SynthesisOutput,
)


def test_cli_parser():
    parser = build_parser()

    # run command
    args = parser.parse_args(["run", "--query", "Test Query", "--output", "out.json"])
    assert args.command == "run"
    assert args.query == "Test Query"
    assert args.output == "out.json"

    # search command
    args = parser.parse_args(["search", "-q", "Test Query", "--output", "papers.json"])
    assert args.command == "search"
    assert args.query == "Test Query"
    assert args.output == "papers.json"

    # discover alias command
    args = parser.parse_args(["discover", "-q", "Test Query"])
    assert args.command == "discover"

    # extract command
    args = parser.parse_args(["extract", "-i", "papers.json", "-o", "extractions.json"])
    assert args.command == "extract"
    assert args.input == "papers.json"

    # synthesize command
    args = parser.parse_args(
        [
            "synthesize",
            "-i",
            "extractions.json",
            "-p",
            "papers.json",
            "-o",
            "synth.json",
        ]
    )
    assert args.command == "synthesize"
    assert args.input == "extractions.json"
    assert args.papers == "papers.json"

    # write command
    args = parser.parse_args(
        ["write", "-i", "synth.json", "-p", "papers.json", "-o", "draft.md"]
    )
    assert args.command == "write"
    assert args.input == "synth.json"
    assert args.papers == "papers.json"

    # verify command
    args = parser.parse_args(
        ["verify", "--draft", "draft.md", "--papers", "papers.json", "-o", "verif.json"]
    )
    assert args.command == "verify"
    assert args.draft == "draft.md"
    assert args.papers == "papers.json"
    assert args.output == "verif.json"


@pytest.mark.anyio
async def test_cli_extract_file_io(tmp_path):
    papers_data = [
        {
            "id": "1",
            "doi": "10.1000/test1",
            "title": "Test Paper 1",
            "abstract": "This is test abstract 1 with significant findings.",
        }
    ]
    in_file = tmp_path / "papers.json"
    in_file.write_text(json.dumps(papers_data), encoding="utf-8")
    out_file = tmp_path / "extractions.json"

    parser = build_parser()
    args = parser.parse_args(["extract", "-i", str(in_file), "-o", str(out_file)])

    with patch("vera.cli.ExtractionAgent") as mock_agent_cls:
        mock_instance = MagicMock()
        mock_instance.return_value = PaperExtraction(
            paper_id="1",
            doi="10.1000/test1",
            title="Test Paper 1",
            claims=["Claim 1"],
        )
        mock_agent_cls.return_value = mock_instance

        code = await handle_extract(args)
        assert code == 0
        assert out_file.exists()


@pytest.mark.anyio
async def test_cli_synthesize_file_io(tmp_path):
    extractions_data = [
        {
            "paper_id": "1",
            "doi": "10.1000/test1",
            "title": "Test Paper 1",
            "claims": ["Claim 1"],
        }
    ]
    in_file = tmp_path / "extractions.json"
    in_file.write_text(json.dumps(extractions_data), encoding="utf-8")
    out_file = tmp_path / "synth.json"

    parser = build_parser()
    args = parser.parse_args(["synthesize", "-i", str(in_file), "-o", str(out_file)])

    with patch("vera.cli.SynthesisAgent") as mock_agent_cls:
        mock_instance = MagicMock()
        mock_instance.return_value = SynthesisOutput(
            consensus=["Consensus 1"],
            contradictions=[],
            open_gaps=[],
        )
        mock_agent_cls.return_value = mock_instance

        code = await handle_synthesize(args)
        assert code == 0
        assert out_file.exists()


@pytest.mark.anyio
async def test_cli_write_file_io(tmp_path):
    synth_data = {
        "clusters": [],
        "consensus": ["Consensus 1"],
        "contradictions": [],
        "open_gaps": [],
    }
    papers_data = [
        {
            "id": "1",
            "doi": "10.1000/test1",
            "title": "Test Paper 1",
            "abstract": "Abstract 1",
        }
    ]
    synth_file = tmp_path / "synth.json"
    papers_file = tmp_path / "papers.json"
    draft_file = tmp_path / "draft.md"

    synth_file.write_text(json.dumps(synth_data), encoding="utf-8")
    papers_file.write_text(json.dumps(papers_data), encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(
        ["write", "-i", str(synth_file), "-p", str(papers_file), "-o", str(draft_file)]
    )

    with patch("vera.cli.WriterAgent") as mock_agent_cls:
        mock_instance = MagicMock()
        mock_instance.return_value = RelatedWorkDraft(
            markdown="# Related Work\n\nDraft content [R1]."
        )
        mock_agent_cls.return_value = mock_instance

        code = await handle_write(args)
        assert code == 0
        assert draft_file.exists()
        assert "[R1]" in draft_file.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_cli_verify_file_io(tmp_path):
    draft_file = tmp_path / "draft.md"
    draft_file.write_text(
        "# Related Work\nAlphaFold [R1] achieves atomic accuracy.", encoding="utf-8"
    )
    papers_file = tmp_path / "papers.json"
    papers_file.write_text(
        json.dumps(
            [
                {
                    "id": "1",
                    "doi": "10.1038/s41586-021-03819-2",
                    "title": "AlphaFold",
                    "abstract": "Predicts atomic accuracy.",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "verification.json"

    from vera.cli import handle_verify
    from vera.schemas import EntailmentLabel, VerificationReport, VerifiedClaim

    parser = build_parser()
    args = parser.parse_args(
        [
            "verify",
            "--draft",
            str(draft_file),
            "--papers",
            str(papers_file),
            "-o",
            str(out_file),
        ]
    )

    with patch("vera.agents.verification_agent.VerificationAgent") as mock_agent_cls:
        mock_instance = MagicMock()
        mock_instance.return_value = VerificationReport(
            claims=[
                VerifiedClaim(
                    claim_id="C1",
                    claim_text="AlphaFold achieves atomic accuracy.",
                    cited_references=["R1"],
                    label=EntailmentLabel.SUPPORTED,
                    confidence=0.95,
                )
            ],
            faithfulness_score=100.0,
            total_claims=1,
            supported_claims=1,
        )
        mock_agent_cls.return_value = mock_instance

        code = await handle_verify(args)
        assert code == 0
        assert out_file.exists()
        verif_data = json.loads(out_file.read_text(encoding="utf-8"))
        assert verif_data["faithfulness_score"] == 100.0
