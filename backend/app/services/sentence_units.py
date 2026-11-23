"""Segment step: one `SentenceUnit` per original abstract sentence (DEC-ARCH-35). No model call; the unit keeps the parent
sentence index and character offsets, so every later citation can be traced to the original text.
"""
from __future__ import annotations

from app.models import SentenceUnit
from app.utils.sentence_splitter import SplitSentence, split_abstract_into_sentences


def _unit(paper_id: str, sentence: SplitSentence, index: int, text: str) -> SentenceUnit:
    return SentenceUnit(
        unit_id=f"s{sentence.sentence_id}.{index}",
        paper_id=paper_id,
        sentence_id=sentence.sentence_id,
        parent_start=sentence.start_char,
        parent_end=sentence.end_char,
        text=text,
    )


def sentences_as_units(paper_id: str, abstract: str) -> list[SentenceUnit]:
    """Segment: One unit per original sentence, preserving 1:1 parent character offsets (DEC-ARCH-35)."""
    return [_unit(paper_id, sentence, 1, sentence.text) for sentence in split_abstract_into_sentences(abstract)]

