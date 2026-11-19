"""Splits generated text into sentences for the evaluation and extracts or cleans the `[Rn]` citation tags. Not the splitter of
abstracts: see sentence_splitter.py, which has different rules and keeps character offsets.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

# Known abbreviations in academic / scientific text
ACADEMIC_ABBREVIATIONS = [
    "et al.",
    "e.g.",
    "i.e.",
    "cf.",
    "vs.",
    "viz.",
    "etc.",
    "fig.",
    "figs.",
    "eq.",
    "eqs.",
    "ref.",
    "refs.",
    "sec.",
    "vol.",
    "no.",
    "ch.",
    "p.",
    "pp.",
    "dr.",
    "prof.",
    "mr.",
    "mrs.",
    "ms.",
    "ph.d.",
    "dept.",
    "univ.",
    "approx.",
    "app.",
    "al.",
]

# Regex to find citation tags: a single label [R1], [R12] or a group [R1, R2]
CITATION_TAG_PATTERN = re.compile(r"\[\s*R\d+(?:\s*,\s*R\d+)*\s*\]")
_CITATION_LABEL_PATTERN = re.compile(r"R(\d+)")

# Placeholder for protected periods
PERIOD_PLACEHOLDER = "___PERIOD_PLACEHOLDER___"


class ParsedSentence(BaseModel):
    sentence_id: int
    text: str
    clean_text: str
    citation_labels: list[str] = Field(default_factory=list)
    start_char: int = 0
    end_char: int = 0


def extract_citation_labels(text: str) -> list[str]:
    """Extract all [Rn] citation labels from text, preserving appearance order."""
    return [f"R{m}" for tag in CITATION_TAG_PATTERN.findall(text) for m in _CITATION_LABEL_PATTERN.findall(tag)]


def clean_citation_tags(text: str) -> str:
    """Remove [Rn] citation tags and normalize spacing."""
    cleaned = CITATION_TAG_PATTERN.sub("", text)
    # Collapse multiple spaces
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _protect_abbreviations_and_numbers(text: str) -> str:
    """Replace periods in abbreviations, initials, and decimals with placeholders."""
    # 1. Protect academic abbreviations preserving original casing
    for abbr in ACADEMIC_ABBREVIATIONS:
        abbr_pattern = re.compile(re.escape(abbr), re.IGNORECASE)
        text = abbr_pattern.sub(
            lambda m: m.group(0).replace(".", PERIOD_PLACEHOLDER), text
        )

    # 2. Protect numbers with decimals e.g. 0.05, 3.14
    text = re.sub(r"(\d+)\.(\d+)", rf"\1{PERIOD_PLACEHOLDER}\2", text)

    # 3. Protect author initials like J. Smith or A. B. Taylor
    text = re.sub(r"\b([A-Z])\.", rf"\1{PERIOD_PLACEHOLDER}", text)

    return text


def _restore_placeholders(text: str) -> str:
    """Restore period placeholders back to original periods."""
    return text.replace(PERIOD_PLACEHOLDER, ".")


def split_scientific_sentences(text: str) -> list[ParsedSentence]:
    """Split academic text into structured sentences with citation attribution."""
    if not text or not text.strip():
        return []

    # First, split by double newlines (paragraphs) to respect paragraph boundaries
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    parsed_sentences: list[ParsedSentence] = []
    sentence_id = 1
    current_char_offset = 0

    for paragraph in paragraphs:
        # Protect abbreviations in paragraph
        protected_paragraph = _protect_abbreviations_and_numbers(paragraph)

        # Split on sentence terminals (. ! ?) followed by whitespace
        raw_splits = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[{])", protected_paragraph)

        # Post-process splits: if a split starts with citation tags e.g. "[R1] Next sentence",
        # attach the citation tag to the previous sentence if previous sentence ended with punctuation
        refined_splits: list[str] = []
        for segment in raw_splits:
            segment = segment.strip()
            if not segment:
                continue

            # Check if segment starts with a citation tag that belongs to the prior sentence
            leading_citation_match = re.match(rf"^((?:{CITATION_TAG_PATTERN.pattern}\s*)+)(.*)$", segment)
            if (
                leading_citation_match
                and refined_splits
                and re.search(r"[.!?]$", refined_splits[-1])
            ):
                lead_citations = leading_citation_match.group(1).strip()
                remainder = leading_citation_match.group(2).strip()

                # Attach lead_citations before the period of the previous sentence
                prev = refined_splits[-1]
                punct = prev[-1]
                refined_splits[-1] = f"{prev[:-1]} {lead_citations}{punct}"

                if remainder:
                    refined_splits.append(remainder)
            else:
                refined_splits.append(segment)

        for raw_sentence in refined_splits:
            raw_sentence = raw_sentence.strip()
            if not raw_sentence:
                continue

            # Restore original text
            sentence_text = _restore_placeholders(raw_sentence)
            clean_text = clean_citation_tags(sentence_text)
            citations = extract_citation_labels(sentence_text)

            start_pos = current_char_offset
            end_pos = start_pos + len(sentence_text)
            current_char_offset = end_pos + 1

            parsed_sentences.append(
                ParsedSentence(
                    sentence_id=sentence_id,
                    text=sentence_text,
                    clean_text=clean_text,
                    citation_labels=citations,
                    start_char=start_pos,
                    end_char=end_pos,
                )
            )
            sentence_id += 1

    return parsed_sentences
