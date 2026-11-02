from __future__ import annotations

import pytest
from app.evaluation.ast_parser import (
    calculate_title_similarity,
    parse_markdown_report,
)
from app.evaluation.integrity_checker import (
    calculate_bc,
    calculate_pcr,
    calculate_vcr,
    evaluate_markdown_integrity,
    evaluate_structural_integrity,
    verify_reference_parity,
)
from app.utils.sentence_tokenizer import (
    clean_citation_tags,
    extract_citation_labels,
    split_scientific_sentences,
)
from app.models import Claim, OpenGapCandidate, Paper, ReportReference, ResearchReport, RhetoricalType, SynthesisOutput


@pytest.fixture
def sample_references() -> list[ReportReference]:
    return [
        ReportReference(
            label=f"R{i}",
            paper_id=f"p_{i}",
            title=f"Paper Title Number {i}",
            source="arxiv",
            year=2020 + i,
            url=f"https://arxiv.org/abs/200{i}.000{i}",
        )
        for i in range(1, 11)
    ]


def test_clean_report_full_integrity(sample_references: list[ReportReference]):
    markdown = """# Related Work on Deep Learning

Recent progress in transformer architectures has accelerated NLP tasks [R1].
Further advancements in parameter-efficient fine-tuning were explored by [R2].
Additionally, retrieval mechanisms demonstrate strong synergy with language models [R3], improving reasoning [R1].

## References
- [R1] Paper Title Number 1, 2021. https://arxiv.org/abs/2001.0001
- [R2] Paper Title Number 2, 2022. https://arxiv.org/abs/2002.0002
- [R3] Paper Title Number 3, 2023. https://arxiv.org/abs/2003.0003
"""
    scores, parsed = evaluate_markdown_integrity(markdown, sample_references)

    assert scores.total_body_citations == 4  # R1, R2, R3, R1
    assert scores.valid_body_citations == 4
    assert scores.cited_paper_count == 3  # R1, R2, R3
    assert scores.valid_citation_ratio == 1.0
    assert scores.bibliography_coverage == 0.3  # 3 out of 10
    assert scores.phantom_citation_rate == 0.0
    assert scores.reference_section_parity is True
    assert parsed.has_references_section is True
    assert len(parsed.reference_entries) == 3


def test_reference_lines_that_look_like_link_definitions_do_not_swallow_body_citations() -> None:
    markdown = (
        "## Related Work\n\nProbing shows syntax is encoded [R1], [R2].\n\n"
        "## References\n\n[R1]: oarw:29324482  \n[R2]: oarw:45418002  \n"
    )

    parsed = parse_markdown_report(markdown)

    assert parsed.unique_body_citations == ["R1", "R2"]
    assert [entry.label for entry in parsed.reference_entries] == ["R1", "R2"]


def test_phantom_citations_in_body(sample_references: list[ReportReference]):
    markdown = """In this review, we examine [R1] and [R2].
However, unsupported claims cite phantom papers [R15] and [R99].

## References
- [R1] Paper Title Number 1, 2021.
- [R2] Paper Title Number 2, 2022.
"""
    scores, parsed = evaluate_markdown_integrity(markdown, sample_references)

    assert scores.total_body_citations == 4  # R1, R2, R15, R99
    assert scores.valid_body_citations == 2  # R1, R2
    assert scores.valid_citation_ratio == 0.5
    assert scores.phantom_citation_rate == 0.5
    assert scores.bibliography_coverage == 0.2  # 2 out of 10
    assert scores.reference_section_parity is True


def test_code_block_isolation(sample_references: list[ReportReference]):
    markdown = """Here is the actual academic prose [R1].

```python
# Dummy code example mentioning [R15] and [R99]
def test():
    return "[R20]"
```

Another valid sentence citing [R2].

## References
- [R1] Paper Title Number 1, 2021.
- [R2] Paper Title Number 2, 2022.
"""
    scores, parsed = evaluate_markdown_integrity(markdown, sample_references)

    # Citations in code blocks should be completely excluded
    assert scores.total_body_citations == 2  # Only R1 and R2
    assert scores.valid_citation_ratio == 1.0
    assert scores.phantom_citation_rate == 0.0
    assert "R15" not in parsed.body_citation_labels
    assert "R99" not in parsed.body_citation_labels
    assert "R20" not in parsed.body_citation_labels


def test_reference_section_exclusion_from_body_count(sample_references: list[ReportReference]):
    markdown = """This is the body citing only [R1].

## References
- [R1] Paper Title Number 1, 2021.
- [R2] Paper Title Number 2, 2022.
- [R3] Paper Title Number 3, 2023.
- [R4] Paper Title Number 4, 2024.
- [R5] Paper Title Number 5, 2025.
"""
    scores, parsed = evaluate_markdown_integrity(markdown, sample_references)

    # Body citation count must be 1, NOT 6!
    assert scores.total_body_citations == 1
    assert scores.cited_paper_count == 1
    assert parsed.body_citation_labels == ["R1"]


def test_sentence_tokenization_with_academic_abbreviations():
    text = (
        "Recent experiments by Vaswani et al. [R1] show high accuracy (p < 0.05). "
        "In contrast, Devlin et al. [R2] propose BERT e.g. for NLU tasks. "
        "Further details are described in Fig. 1 and Eq. 2."
    )
    sentences = split_scientific_sentences(text)

    assert len(sentences) == 3
    assert sentences[0].citation_labels == ["R1"]
    assert "p < 0.05" in sentences[0].text
    assert "et al." in sentences[0].text

    assert sentences[1].citation_labels == ["R2"]
    assert "e.g." in sentences[1].text

    assert sentences[2].citation_labels == []
    assert "Fig. 1" in sentences[2].text
    assert "Eq. 2" in sentences[2].text


def test_reference_section_parity_missing_entry(sample_references: list[ReportReference]):
    markdown = """The body cites both [R1] and [R2].

## References
- [R1] Paper Title Number 1, 2021.
"""
    scores, _ = evaluate_markdown_integrity(markdown, sample_references)

    assert scores.reference_section_parity is False
    assert scores.parity_details["missing_in_references"] == ["R2"]


def test_reference_section_parity_phantom_entry(sample_references: list[ReportReference]):
    markdown = """The body cites [R1].

## References
- [R1] Paper Title Number 1, 2021.
- [R99] Some Completely Hallucinated Paper, 2025.
"""
    scores, _ = evaluate_markdown_integrity(markdown, sample_references)

    assert scores.reference_section_parity is False
    assert scores.parity_details["phantom_in_references"] == ["R99"]


def test_reference_section_parity_corrupted_title(sample_references: list[ReportReference]):
    markdown = """The body cites [R1].

## References
- [R1] Completely Wrong Hallucinated Title About Quantum Physics, 2021.
"""
    scores, _ = evaluate_markdown_integrity(markdown, sample_references)

    assert scores.reference_section_parity is False
    assert "R1" in scores.parity_details["corrupted_metadata_labels"]


def test_title_similarity_computation():
    true_title = "Attention Is All You Need for Natural Language Processing"
    
    # Exact match
    assert calculate_title_similarity(true_title, true_title) == 1.0

    # Partial / truncated match
    similar_title = "Attention Is All You Need"
    sim = calculate_title_similarity(similar_title, true_title)
    assert sim >= 0.5

    # Completely different title
    unrelated_title = "Deep Reinforcement Learning for Robotics Control"
    sim_unrelated = calculate_title_similarity(unrelated_title, true_title)
    assert sim_unrelated < 0.2


def test_empty_markdown_report(sample_references: list[ReportReference]):
    scores, parsed = evaluate_markdown_integrity("", sample_references)

    assert scores.total_body_citations == 0
    assert scores.valid_body_citations == 0
    assert scores.valid_citation_ratio == 0.0
    assert scores.bibliography_coverage == 0.0
    assert scores.phantom_citation_rate == 0.0
    assert scores.reference_section_parity is True
    assert parsed.has_references_section is False


def test_research_report_integration(sample_references: list[ReportReference]):
    papers = [
        Paper(
            id=f"p_{i}",
            title=f"Paper Title Number {i}",
            abstract=f"Abstract text for paper {i}...",
            source="arxiv",
            year=2020 + i,
        )
        for i in range(1, 11)
    ]
    extractions = [
        Claim(paper_id=p.id, text=f"Claim from {p.id}", rhetorical_type=RhetoricalType.RESULT)
        for p in papers
    ]
    synthesis = SynthesisOutput(
        open_gaps=[OpenGapCandidate(text="Gap 1")],
    )
    report = ResearchReport(
        question="What are recent advances in NLP?",
        papers=papers,
        extractions=extractions,
        synthesis=synthesis,
        related_work_markdown="""Recent methods [R1] and [R2] have achieved strong results.

## References
- [R1] Paper Title Number 1, 2021.
- [R2] Paper Title Number 2, 2022.
""",
        references=sample_references,
    )

    scores, parsed_report = evaluate_structural_integrity(report)

    assert scores.valid_citation_ratio == 1.0
    assert scores.bibliography_coverage == 0.2
    assert scores.reference_section_parity is True
    assert scores.cited_paper_count == 2
    assert len(parsed_report.sentences) == 1
    assert parsed_report.sentences[0].citation_labels == ["R1", "R2"]
    assert parsed_report.sentences[0].clean_text == "Recent methods and have achieved strong results."


def test_grouped_citation_label_of_writer_prompt_example_is_counted() -> None:
    from app.services.pipeline import SECTIONED_WRITER_PROMPT

    line = next(line for line in SECTIONED_WRITER_PROMPT.splitlines() if "[R1, R2]" in line)
    sentence = split_scientific_sentences(line.strip().strip('",').replace('"text": "', ""))[0]
    assert sentence.citation_labels == ["R1", "R2"]
    assert "[" not in sentence.clean_text
