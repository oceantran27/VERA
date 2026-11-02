from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.models import Claim, OpenGapCandidate, Paper, RhetoricalType
from app.services.pipeline import WriterAgent, _extract_citation_labels, _flag_untraceable_citations


def _paper(paper_id: str, title: str = "T") -> Paper:
    return Paper(id=paper_id, title=title, abstract="Abstract.", source="arxiv")


def _claim(paper_id: str, text: str) -> Claim:
    return Claim(paper_id=paper_id, text=text, rhetorical_type=RhetoricalType.RESULT)


def test_extract_citation_labels_dedupes_and_preserves_order() -> None:
    markdown = "First [R2] then [R1] then [R2] again."
    assert _extract_citation_labels(markdown) == ["R2", "R1", "R2"]


def test_extract_citation_labels_reads_grouped_label_of_writer_prompt_example() -> None:
    from app.services.pipeline import SECTIONED_WRITER_PROMPT

    sentence = next(line for line in SECTIONED_WRITER_PROMPT.splitlines() if "[R1, R2]" in line)
    assert _extract_citation_labels(sentence) == ["R1", "R2"]


def test_flag_untraceable_citations_flags_paper_with_no_claims() -> None:
    label_to_paper_id = {"R1": "p1", "R2": "p2"}
    markdown = "Method X works well [R1]. Method Y is unproven [R2].\n\n## References\n- [R1] ...\n- [R2] ..."

    # p2 has no claim in the graph (e.g. its extraction failed) — only p1 is valid.
    flags = _flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids={"p1"})

    assert len(flags) == 1
    assert "[R2]" in flags[0]


def test_flag_untraceable_citations_ignores_references_section_and_valid_labels() -> None:
    label_to_paper_id = {"R1": "p1"}
    markdown = "Method X works well [R1].\n\n## References\n- [R1] Some Title, 2024."

    flags = _flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids={"p1"})

    assert flags == []


def test_writer_agent_forward_builds_graph_payload_and_flags_bad_citation() -> None:
    agent = WriterAgent()
    papers = [_paper("p1", "Paper One"), _paper("p2", "Paper Two")]
    # p2 exists in the bibliography (searched), but has NO claim — extraction failed for it.
    claims = [_claim("p1", "BERT improves accuracy.")]
    open_gaps = [OpenGapCandidate(text="Federated approaches remain unexplored.")]

    agent.predictor = MagicMock(
        return_value=SimpleNamespace(
            markdown=(
                "BERT improves accuracy on benchmark tasks [R1]. "
                "Related work in federated settings is promising [R2].\n\n"
                "## References\n- [R1] Paper One, 2024.\n- [R2] Paper Two, 2024."
            )
        )
    )

    draft = agent.forward(
        question="How does BERT perform?", claims=claims, open_gaps=open_gaps, papers=papers
    )

    # The predictor was called with the graph, not free-text synthesis.
    call_kwargs = agent.predictor.call_args.kwargs
    claims_sent = json.loads(call_kwargs["claims_json"])
    assert claims_sent == [
        {"claim_id": claims[0].claim_id, "paper_id": "p1", "text": "BERT improves accuracy.", "rhetorical_type": "RESULT"}
    ]
    gaps_sent = json.loads(call_kwargs["open_gaps_json"])
    assert gaps_sent == [{"text": "Federated approaches remain unexplored.", "concept_id": None}]

    # [R2] cites paper_two, which has no claim in the graph -> flagged.
    assert len(draft.citation_flags) == 1
    assert "[R2]" in draft.citation_flags[0]


def test_writer_agent_forward_no_flags_when_all_citations_trace_to_claims() -> None:
    agent = WriterAgent()
    papers = [_paper("p1", "Paper One")]
    claims = [_claim("p1", "BERT improves accuracy.")]

    agent.predictor = MagicMock(
        return_value=SimpleNamespace(
            markdown="BERT improves accuracy [R1].\n\n## References\n- [R1] Paper One, 2024."
        )
    )

    draft = agent.forward(question="q", claims=claims, open_gaps=[], papers=papers)

    assert draft.citation_flags == []
