"""Splits an abstract into sentences for Segment, keeping the exact character offsets of each sentence in the original text
(1:1 provenance, CLAUDE.md invariants). Not the splitter of generated text: see sentence_tokenizer.py, which has different rules.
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
    "secs.",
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
    "tab.",
    "tabs.",
]

# Single-character placeholder to maintain 1:1 index parity with original string
PERIOD_PLACEHOLDER = "\x00"


class SplitSentence(BaseModel):
    sentence_id: int
    text: str
    start_char: int
    end_char: int


def _protect_abbreviations_and_numbers(text: str) -> str:
    """Replace periods in abbreviations, initials, and decimals with a 1-character placeholder."""
    # 1. Protect academic abbreviations preserving original casing with word boundary
    for abbr in ACADEMIC_ABBREVIATIONS:
        abbr_pattern = re.compile(rf"\b{re.escape(abbr)}", re.IGNORECASE)
        text = abbr_pattern.sub(
            lambda m: m.group(0).replace(".", PERIOD_PLACEHOLDER), text
        )

    # 2. Protect numbers with decimals e.g. 0.05, 3.14, 99.9%
    text = re.sub(r"(\d+)\.(\d+)", rf"\1{PERIOD_PLACEHOLDER}\2", text)

    # 3. Protect author initials like J. Smith or A. B. Taylor
    text = re.sub(r"\b([A-Z])\.", rf"\1{PERIOD_PLACEHOLDER}", text)

    return text


def _restore_placeholders(text: str) -> str:
    """Restore period placeholders back to original periods."""
    return text.replace(PERIOD_PLACEHOLDER, ".")


def split_abstract_into_sentences(text: str) -> list[SplitSentence]:
    """Split raw scientific abstract into sentences while preserving exact char offsets.
    
    Guarantees that for every sentence in the returned list:
    `text[sentence.start_char:sentence.end_char] == sentence.text`
    """
    if not text or not text.strip():
        return []

    # Protect abbreviations and decimals in a parallel 1:1 mapped string
    protected = _protect_abbreviations_and_numbers(text)

    # Regex matches sentence terminal (. ! ?) followed by whitespace and uppercase/quote/bracket/digit
    pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[{])")
    
    sentences: list[SplitSentence] = []
    sentence_id = 1

    last_end = 0
    raw_spans: list[tuple[int, int]] = []
    for match in pattern.finditer(protected):
        seg_start = last_end
        seg_end = match.start()
        if seg_end > seg_start:
            raw_spans.append((seg_start, seg_end))
        last_end = match.end()
    if last_end < len(text):
        raw_spans.append((last_end, len(text)))

    for start_idx, end_idx in raw_spans:
        chunk = text[start_idx:end_idx]
        stripped_chunk = chunk.strip()
        if not stripped_chunk:
            continue

        l_trim = len(chunk) - len(chunk.lstrip())
        r_trim = len(chunk) - len(chunk.rstrip())
        exact_start = start_idx + l_trim
        exact_end = end_idx - r_trim
        sentence_text = text[exact_start:exact_end]

        sentences.append(
            SplitSentence(
                sentence_id=sentence_id,
                text=sentence_text,
                start_char=exact_start,
                end_char=exact_end,
            )
        )
        sentence_id += 1

    return sentences
