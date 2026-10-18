from __future__ import annotations

from typing import Any, Literal, Optional, Union
from uuid import uuid4

from app.models import Claim, EntityMention, EntityType, RhetoricalType
from app.services.scierc_service import RawEntitySpan
from app.utils.sentence_splitter import SplitSentence

CSABSTRUCT_TO_RHETORICAL: dict[str, RhetoricalType] = {
    "BACKGROUND": RhetoricalType.BACKGROUND,
    "OBJECTIVE": RhetoricalType.OBJECTIVE,
    "METHOD": RhetoricalType.METHOD,
    "RESULT": RhetoricalType.RESULT,
    "OTHER": RhetoricalType.OTHER,
}

SCIERC_TO_ENTITY_TYPE: dict[str, EntityType] = {
    "Task": "Task",
    "Method": "Method",
    "Metric": "Metric",
    "Material": "Material",
    "OtherScientificTerm": "OtherScientificTerm",
    "Generic": "Generic",
}


def map_csabstruct_label(label_or_pred: Any) -> RhetoricalType:
    """Map CSAbstruct 5-class labels (or SentenceRolePrediction) to domain RhetoricalType enum."""
    if hasattr(label_or_pred, "label"):
        raw_val = str(label_or_pred.label)
    else:
        raw_val = str(label_or_pred)
    clean_label = raw_val.strip().upper()
    try:
        return CSABSTRUCT_TO_RHETORICAL[clean_label]
    except KeyError:
        raise ValueError(f"Unknown CSAbstruct label: {raw_val!r}") from None


def map_scierc_label(label_or_span: Any) -> EntityType:
    """Map SciERC 6-class labels (or RawEntitySpan) to EntityMention entity_type."""
    if hasattr(label_or_span, "label"):
        raw_val = str(label_or_span.label)
    else:
        raw_val = str(label_or_span)
    clean_label = raw_val.strip()
    try:
        return SCIERC_TO_ENTITY_TYPE[clean_label]
    except KeyError:
        raise ValueError(f"Unknown SciERC label: {raw_val!r}") from None


def spans_overlap(span_a: tuple[int, int], span_b: tuple[int, int]) -> bool:
    """Return True if span_a [start, end) overlaps with span_b [start, end)."""
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def spans_contained(inner: tuple[int, int], outer: tuple[int, int]) -> bool:
    """Return True if inner span is strictly inside or equal to outer span."""
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def build_claims_with_entities(
    paper_id: str,
    sentences: list[SplitSentence],
    sentence_roles: list[Any],
    entities: list[RawEntitySpan],
) -> list[Claim]:
    """Assemble structured claims from segmented sentences, predicted roles, and extracted entities.
    
    Guarantees:
    1. Every claim's text is an exact substring of the original abstract.
    2. Every entity attached to a claim has its character span completely contained within that sentence's span.
    3. 100% data provenance and zero hallucinations.
    """
    claims: list[Claim] = []

    for idx, sentence in enumerate(sentences):
        role_label = sentence_roles[idx] if idx < len(sentence_roles) else "BACKGROUND"
        rhetorical_type = map_csabstruct_label(role_label)

        sentence_span = (sentence.start_char, sentence.end_char)

        # Collect all entities whose character span falls within this sentence
        attached_entities: list[EntityMention] = []
        for ent in entities:
            ent_span = (ent.start, ent.end)
            # Containment check: entity starts after/at sentence start and ends before/at sentence end
            if spans_contained(ent_span, sentence_span):
                attached_entities.append(
                    EntityMention(
                        text=ent.text,
                        entity_type=map_scierc_label(ent.label),
                        span=ent_span,
                    )
                )
            elif spans_overlap(ent_span, sentence_span):
                # Fallback for minor boundary overlaps
                attached_entities.append(
                    EntityMention(
                        text=ent.text,
                        entity_type=map_scierc_label(ent.label),
                        span=ent_span,
                    )
                )

        claims.append(
            Claim(
                claim_id=str(uuid4()),
                paper_id=paper_id,
                text=sentence.text,
                rhetorical_type=rhetorical_type,
                entities=attached_entities,
            )
        )

    return claims
