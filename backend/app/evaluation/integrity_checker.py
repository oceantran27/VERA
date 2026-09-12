from __future__ import annotations

from typing import Any
from app.evaluation.ast_parser import parse_markdown_report
from app.evaluation.eval_models import (
    ParsedMarkdownReport,
    ParsedReferenceEntry,
    StructuralIntegrityScores,
)
from app.models import ReportReference, ResearchReport


def calculate_vcr(body_citations: list[str], valid_labels: set[str]) -> float:
    """Calculate Valid Citation Ratio (VCR).

    VCR is the proportion of inline citation occurrences in the body that point to
    valid bibliography paper labels (e.g. R1..Rn).
    """
    if not body_citations:
        return 0.0
    valid_count = sum(1 for label in body_citations if label in valid_labels)
    return round(valid_count / len(body_citations), 4)


def calculate_bc(unique_body_citations: list[str], valid_labels: set[str]) -> float:
    """Calculate Bibliography Coverage (BC).

    BC measures the proportion of retrieved bibliography papers that are actually
    cited at least once in the body text.
    """
    if not valid_labels:
        return 0.0
    cited_valid = set(unique_body_citations).intersection(valid_labels)
    return round(len(cited_valid) / len(valid_labels), 4)


def calculate_pcr(vcr: float) -> float:
    """Calculate Phantom Citation Rate (PCR).

    PCR is the proportion of citation occurrences that do not match any available paper.
    """
    return round(1.0 - vcr, 4)


def verify_reference_parity(
    unique_body_citations: list[str],
    reference_entries: list[ParsedReferenceEntry],
    valid_references: list[ReportReference],
) -> tuple[bool, dict[str, Any]]:
    """Verify Reference Section Parity (Citation-Aligned Parity).

    Criteria:
    1. Coverage: Every valid paper cited in the body must be listed in the ## References section.
    2. No Phantoms: No label in ## References should be outside the valid reference pool.
    3. Metadata Consistency: Reference titles in markdown must match ground truth titles (>= 50% token overlap).
    """
    valid_labels = {ref.label for ref in valid_references}
    cited_valid_labels = set(unique_body_citations).intersection(valid_labels)
    rendered_labels = {entry.label for entry in reference_entries}

    missing_in_refs = sorted(list(cited_valid_labels - rendered_labels))
    phantom_in_refs = sorted(list(rendered_labels - valid_labels))
    corrupted_metadata_entries = [
        entry.label
        for entry in reference_entries
        if entry.label in valid_labels and not entry.is_metadata_valid
    ]

    is_parity = (
        len(missing_in_refs) == 0
        and len(phantom_in_refs) == 0
        and len(corrupted_metadata_entries) == 0
    )

    # If body has citations, references section must not be empty
    if cited_valid_labels and not reference_entries:
        is_parity = False

    uncited_labels = sorted(list(valid_labels - cited_valid_labels))

    details = {
        "cited_body_labels": sorted(list(cited_valid_labels)),
        "uncited_body_labels": uncited_labels,
        "rendered_reference_labels": sorted(list(rendered_labels)),
        "missing_in_references": missing_in_refs,
        "phantom_in_references": phantom_in_refs,
        "corrupted_metadata_labels": corrupted_metadata_entries,
        "is_parity": is_parity,
    }

    return is_parity, details


def evaluate_markdown_integrity(
    markdown_text: str,
    references: list[ReportReference],
) -> tuple[StructuralIntegrityScores, ParsedMarkdownReport]:
    """Evaluate structural integrity on raw markdown text and ground truth references."""
    parsed_report = parse_markdown_report(markdown_text, references)
    valid_labels = {ref.label for ref in references}

    total_citations = len(parsed_report.body_citation_labels)
    vcr = calculate_vcr(parsed_report.body_citation_labels, valid_labels)
    bc = calculate_bc(parsed_report.unique_body_citations, valid_labels)
    pcr = calculate_pcr(vcr) if total_citations > 0 else 0.0

    valid_body_count = sum(
        1 for c in parsed_report.body_citation_labels if c in valid_labels
    )
    cited_count = len(set(parsed_report.unique_body_citations).intersection(valid_labels))

    is_parity, parity_details = verify_reference_parity(
        parsed_report.unique_body_citations,
        parsed_report.reference_entries,
        references,
    )

    scores = StructuralIntegrityScores(
        valid_citation_ratio=vcr,
        bibliography_coverage=bc,
        phantom_citation_rate=pcr,
        reference_section_parity=is_parity,
        total_body_citations=total_citations,
        valid_body_citations=valid_body_count,
        cited_paper_count=cited_count,
        available_paper_count=len(references),
        parity_details=parity_details,
    )

    return scores, parsed_report


def evaluate_structural_integrity(
    report: ResearchReport,
) -> tuple[StructuralIntegrityScores, ParsedMarkdownReport]:
    """Evaluate structural integrity for a saved ResearchReport DTO."""
    return evaluate_markdown_integrity(
        report.related_work_markdown,
        report.references,
    )
