"""Parses a generated Markdown report (with markdown-it) into its sections, sentences, inline `[Rn]` citations and reference
list, as the input of the citation checks in integrity_checker.py.
"""
from __future__ import annotations

import re
from typing import Optional
from markdown_it import MarkdownIt
from markdown_it.token import Token

from app.evaluation.eval_models import (
    ParsedMarkdownReport,
    ParsedReferenceEntry,
)
from app.utils.sentence_tokenizer import (
    extract_citation_labels,
    split_scientific_sentences,
)
from app.models import ReportReference

# Regex to identify References / Bibliography heading
REFERENCES_HEADING_PATTERN = re.compile(
    r"^(references|reference|bibliography|literature cited|works cited)[:\s]*$",
    re.IGNORECASE,
)

# Regex to find reference item start e.g. "[R1] ...", "- [R1] ...", "1. [R1] ..."
REFERENCE_ITEM_PATTERN = re.compile(
    r"^(?:[-*+]|\d+\.)?\s*\[R(\d+)\][:\s]*(.*)$", re.IGNORECASE
)

# "[R1]: ..." at the start of a line
LINK_DEFINITION_PATTERN = re.compile(r"(?im)^(\s*(?:[-*+]|\d+\.)?\s*)\[R(\d+)\]:[ \t]*")

# Regex to extract 4-digit years (1900-2099)
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Regex to extract URLs
URL_PATTERN = re.compile(r"https?://[^\s)\]]+")


def _tokenize_words(text: str) -> set[str]:
    """Tokenize text into lowercase alphanumeric word tokens for fuzzy comparison."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def calculate_title_similarity(extracted_title: str, true_title: str) -> float:
    """Calculate token Jaccard similarity between extracted title and true paper title."""
    if not extracted_title or not true_title:
        return 0.0
    tokens_extracted = _tokenize_words(extracted_title)
    tokens_true = _tokenize_words(true_title)
    if not tokens_extracted or not tokens_true:
        return 0.0
    intersection = tokens_extracted.intersection(tokens_true)
    union = tokens_extracted.union(tokens_true)
    return len(intersection) / len(union)


def parse_reference_line(
    raw_line: str,
    ground_truth_references: Optional[list[ReportReference]] = None,
) -> Optional[ParsedReferenceEntry]:
    """Parse a single line from the References section into a ParsedReferenceEntry."""
    line = raw_line.strip()
    if not line:
        return None

    match = REFERENCE_ITEM_PATTERN.match(line)
    if not match:
        return None

    label_num = match.group(1)
    label = f"R{label_num}"
    content = match.group(2).strip()

    # Extract URL if present
    extracted_url: Optional[str] = None
    url_match = URL_PATTERN.search(content)
    if url_match:
        extracted_url = url_match.group(0)

    # Extract Year if present
    extracted_year: Optional[int] = None
    year_match = YEAR_PATTERN.search(content)
    if year_match:
        extracted_year = int(year_match.group(1))

    # Extracted title approximation: remove URL from content
    title_candidate = URL_PATTERN.sub("", content).strip().rstrip(".,;- ")

    # If ground truth references are provided, match and verify metadata
    matched_paper_id: Optional[str] = None
    is_valid_metadata = False
    similarity_score = 0.0

    if ground_truth_references:
        for ref in ground_truth_references:
            if ref.label == label:
                matched_paper_id = ref.paper_id
                similarity_score = calculate_title_similarity(
                    title_candidate, ref.title
                )
                # If title similarity >= 0.5 (or exact year match + high similarity), consider valid
                if similarity_score >= 0.5:
                    is_valid_metadata = True
                break

    return ParsedReferenceEntry(
        label=label,
        raw_text=line,
        extracted_title=title_candidate or None,
        extracted_url=extracted_url,
        extracted_year=extracted_year,
        matched_paper_id=matched_paper_id,
        is_metadata_valid=is_valid_metadata,
        metadata_match_score=similarity_score,
    )


def parse_markdown_report(
    markdown_text: str,
    ground_truth_references: Optional[list[ReportReference]] = None,
) -> ParsedMarkdownReport:
    """Parse a complete Markdown report into body sentences and structured references."""
    if not markdown_text or not markdown_text.strip():
        return ParsedMarkdownReport(
            body_text="",
            sentences=[],
            body_citation_labels=[],
            unique_body_citations=[],
            reference_entries=[],
            raw_references_text="",
            has_references_section=False,
        )

    # A line "[R1]: oarw:123" is a Markdown link reference definition: markdown-it would consume it and render every
    # "[R1]" in the body as a link, dropping the brackets and the citation. Reference lines are matched with an
    # optional colon (REFERENCE_ITEM_PATTERN), so remove the colon to keep them plain text.
    markdown_text = LINK_DEFINITION_PATTERN.sub(r"\1[R\2] ", markdown_text)

    md = MarkdownIt()
    tokens: list[Token] = md.parse(markdown_text)

    body_chunks: list[str] = []
    reference_chunks: list[str] = []
    in_references_section = False

    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Check for heading that marks References section
        if token.type == "heading_open":
            # The next token is inline text of the heading
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                heading_text = tokens[i + 1].content.strip()
                if REFERENCES_HEADING_PATTERN.match(heading_text):
                    in_references_section = True
                    i += 2  # skip heading_open and inline
                    continue

        if in_references_section:
            # Collect all text under references section
            if token.type == "inline" and token.content.strip():
                reference_chunks.append(token.content.strip())
            elif token.type in ("fence", "code_block"):
                reference_chunks.append(token.content.strip())
        else:
            # In Body section: ignore code fences and code blocks
            if token.type in ("fence", "code_block"):
                i += 1
                continue
            # Collect inline text from paragraphs, list items, etc.
            if token.type == "inline":
                # Filter out code_inline children if present, preserving breaks as spaces
                clean_inline = ""
                if token.children:
                    for child in token.children:
                        if child.type == "softbreak":
                            clean_inline += " "
                        elif child.type == "hardbreak":
                            clean_inline += "\n"
                        elif child.type != "code_inline":
                            clean_inline += child.content
                else:
                    clean_inline = token.content
                if clean_inline.strip():
                    body_chunks.append(clean_inline.strip())

        i += 1

    # Fallback if heading wasn't detected by AST (e.g. raw text "## References")
    body_text = "\n\n".join(body_chunks)
    raw_references_text = "\n".join(reference_chunks)
    has_refs = in_references_section

    if not in_references_section and "## References" in markdown_text:
        parts = markdown_text.split("## References", 1)
        body_text = parts[0].strip()
        raw_references_text = parts[1].strip()
        has_refs = True

    # Tokenize body sentences
    sentences = split_scientific_sentences(body_text)

    # Collect body citations
    body_citations: list[str] = []
    for s in sentences:
        body_citations.extend(s.citation_labels)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_body_citations: list[str] = []
    for label in body_citations:
        if label not in seen:
            seen.add(label)
            unique_body_citations.append(label)

    # Parse individual reference entries
    reference_entries: list[ParsedReferenceEntry] = []
    if raw_references_text:
        for line in raw_references_text.splitlines():
            parsed_entry = parse_reference_line(line, ground_truth_references)
            if parsed_entry:
                reference_entries.append(parsed_entry)

    return ParsedMarkdownReport(
        body_text=body_text,
        sentences=sentences,
        body_citation_labels=body_citations,
        unique_body_citations=unique_body_citations,
        reference_entries=reference_entries,
        raw_references_text=raw_references_text,
        has_references_section=has_refs,
    )
