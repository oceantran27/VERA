from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawEntitySpan:
    text: str
    label: str  # Task, Method, Metric, Material, OtherScientificTerm, Generic
    start: int  # Exact character start offset into original text
    end: int    # Exact character end offset into original text (exclusive)
    confidence: float


# --- Span cleaning (post-processing of tagger output) ---
# The tagger decodes subword by subword, so its spans can cut a word in half ("RO|GUE"), keep a
# dangling parenthesis ("Random Forest (RF") or swallow a connective ("ROUGE and"). SciERC's own
# annotation guideline (Luan et al., 2018, App. A.4) keeps boundaries on whole terms without
# determiners. Cleaning only shrinks/extends a span inside the same word run or bracket pair, so
# every cleaned span is still an exact substring of the source text (P1 invariant).
_EDGE_STOPWORDS = frozenset(
    {"and", "or", "of", "in", "the", "a", "an", "for", "to", "with", "by", "on", "as", "is", "are", "at", "from"}
)
# Bare generic nouns that SciERC labels `Generic` but the tagger sometimes types Task/Method.
_GENERIC_SPANS = frozenset(
    {"model", "models", "approach", "approaches", "method", "methods", "system", "systems", "framework", "technique", "techniques"}
)
_EDGE_PUNCT = " \t\r\n,.;:!?\"'"
_TOKEN = re.compile(r"\S+")


def _unmatched_parens(span: str) -> tuple[list[int], list[int]]:
    """Return (unmatched '(' indices, unmatched ')' indices) within span."""
    opens: list[int] = []
    closes: list[int] = []
    for i, ch in enumerate(span):
        if ch == "(":
            opens.append(i)
        elif ch == ")":
            if opens:
                opens.pop()
            else:
                closes.append(i)
    return opens, closes


def _clean_bounds(text: str, start: int, end: int) -> Optional[tuple[int, int]]:
    """Return cleaned (start, end) or None if the span is not a usable term."""
    for _ in range(4):  # each rule can expose another; converges in a pass or two
        before = (start, end)

        # 1. Word boundaries: finish a word cut in half, and a dangling hyphen ("Fine-" -> "Fine-tuning").
        while start > 0 and text[start - 1].isalnum() and text[start].isalnum():
            start -= 1
        if text[start] == "-" and start > 0 and text[start - 1].isalnum():
            while start > 0 and text[start - 1].isalnum():
                start -= 1
        while end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
            end += 1
        if text[end - 1] == "-":
            while end < len(text) and text[end].isalnum():
                end += 1

        # 2. Brackets must balance inside the span.
        opens, closes = _unmatched_parens(text[start:end])
        if closes:
            end = start + closes[0]
        elif opens:
            if opens[0] == 0:
                start += 1
            elif len(opens) == 1 and end < len(text) and text[end] == ")":
                end += 1
            else:
                end = start + opens[0]

        # 3. Edge punctuation and connectives.
        while start < end and text[start] in _EDGE_PUNCT:
            start += 1
        while end > start and text[end - 1] in _EDGE_PUNCT:
            end -= 1
        tokens = list(_TOKEN.finditer(text, start, end))
        while tokens and tokens[0].group().lower().strip(_EDGE_PUNCT) in _EDGE_STOPWORDS:
            start = tokens.pop(0).end()
            while start < end and text[start].isspace():
                start += 1
        while tokens and tokens[-1].group().lower().strip(_EDGE_PUNCT) in _EDGE_STOPWORDS:
            end = tokens.pop().start()
            while end > start and text[end - 1].isspace():
                end -= 1

        if start >= end:
            return None
        if (start, end) == before:
            break

    span = text[start:end]
    alnum = sum(ch.isalnum() for ch in span)
    if alnum < 2 or not any(ch.isalpha() for ch in span):  # "$k-$", "2"; short acronyms (KD, R2) stay
        return None
    if span.lower() in _GENERIC_SPANS:
        return None
    return start, end


def clean_entity_spans(text: str, spans: list[RawEntitySpan]) -> list[RawEntitySpan]:
    """Repair or drop broken tagger spans; same-offset duplicates keep the most confident one
    (a subword-split term can come back from the tagger as two spans with different types)."""
    cleaned: dict[tuple[int, int], RawEntitySpan] = {}
    for span in spans:
        bounds = _clean_bounds(text, span.start, span.end)
        if bounds is None:
            continue
        start, end = bounds
        fixed = RawEntitySpan(text=text[start:end], label=span.label, start=start, end=end, confidence=span.confidence)
        key = (start, end)
        if key not in cleaned or fixed.confidence > cleaned[key].confidence:
            cleaned[key] = fixed
    result = sorted(cleaned.values(), key=lambda s: (s.start, s.end))
    for span in result:
        assert 0 <= span.start < span.end <= len(text) and text[span.start : span.end] == span.text, (
            f"Span invariant violation after cleaning: {span!r}"
        )
    return result


class SciERCService:
    """Singleton service for token-level Named Entity Recognition on scientific text (P2_EntitySpans).

    Default model: pretrained SciERC token classification model (6 classes: Task, Method, Metric, Material, OtherScientificTerm, Generic).
    Guarantees 100% exact character span fidelity using HuggingFace fast tokenizer `offset_mapping`.
    Supports drop-in custom fine-tuned checkpoints via `model_name_or_path` parameter or
    `SCIERC_TAGGER_MODEL` in configuration / .env.
    """

    _instance: Optional[SciERCService] = None

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name_or_path or settings.scierc_tagger_model

        if device:
            self.device = torch.device(device)
        elif settings.encoder_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(settings.encoder_device)

        # "repo@revision" pins a Hugging Face commit; a plain repo id or local path loads as-is.
        repo, _, revision = self.model_name.partition("@")
        revision = revision or None

        logger.info("Initializing SciERCService with model '%s' on %s", self.model_name, self.device)

        # Robust tokenizer loading (fallback to base scibert vocab if fine-tuned repo omits vocab files)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        except Exception:
            logger.warning(
                "Could not load tokenizer directly from '%s', falling back to 'allenai/scibert_scivocab_uncased'",
                repo,
            )
            self.tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")

        self.model = AutoModelForTokenClassification.from_pretrained(repo, revision=revision).to(self.device)
        self.model.eval()

    @classmethod
    def get_instance(
        cls,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> SciERCService:
        if cls._instance is None:
            cls._instance = cls(model_name_or_path=model_name_or_path, device=device)
        elif model_name_or_path and model_name_or_path != cls._instance.model_name:
            # Reinitialize if a different model path is explicitly requested
            cls._instance = cls(model_name_or_path=model_name_or_path, device=device)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for testing)."""
        cls._instance = None

    def extract_entities_in_sentences(
        self,
        text: str,
        sentences: list,
        window: Optional[int] = None,
    ) -> list[RawEntitySpan]:
        """Tag one sentence at a time, each with `window` neighbouring sentences on both sides as context.

        This matches how SciERC taggers are trained and evaluated (SpERT, DyGIE++, PURE): the sentence is
        the unit, neighbours are context only. A span is kept only if it lies fully inside its target
        sentence, so every returned span belongs to exactly one sentence and offsets stay in `text`
        coordinates (P1 invariant). `sentences` are objects with `start_char`/`end_char` (SplitSentence).
        `window` defaults to `SCIERC_CONTEXT_WINDOW`; 0 means each sentence alone.
        """
        if not text or not sentences:
            return []
        k = get_settings().scierc_context_window if window is None else window
        k = max(0, k)

        spans: list[RawEntitySpan] = []
        for idx, sentence in enumerate(sentences):
            lo = sentences[max(0, idx - k)].start_char
            hi = sentences[min(len(sentences) - 1, idx + k)].end_char
            for span in self.extract_entities(text[lo:hi]):
                start, end = span.start + lo, span.end + lo
                if sentence.start_char <= start and end <= sentence.end_char:
                    spans.append(
                        RawEntitySpan(
                            text=text[start:end], label=span.label, start=start, end=end, confidence=span.confidence
                        )
                    )
        return spans

    def extract_entities(self, text: str) -> list[RawEntitySpan]:
        """Extract scientific entities from text with guaranteed exact character offsets."""
        if not text or not text.strip():
            return []

        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        offset_mapping = encoding.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)[0].cpu().tolist()

        # BIO Tag & Subword Aggregation into Contiguous Entity Spans
        entities: list[RawEntitySpan] = []
        current_entity: Optional[dict] = None

        for token_idx, (pred_id, (start_char, end_char)) in enumerate(zip(preds, offset_mapping)):
            if start_char == end_char:  # Special tokens ([CLS], [SEP], [PAD])
                continue

            raw_tag = self.model.config.id2label.get(pred_id, "O")
            if raw_tag == "O":
                if current_entity:
                    entities.append(self._build_entity_span(text, current_entity))
                    current_entity = None
                continue

            # Parse entity type (strip B- / I-)
            entity_type = raw_tag.split("-", 1)[1] if "-" in raw_tag else (
                raw_tag.split("_", 1)[1] if "_" in raw_tag else raw_tag
            )
            prob_val = float(probs[0][token_idx][pred_id].item())

            # Check whether this token continues the current entity span:
            # 1. Direct subword attachment without space (e.g. Graph + Align -> GraphAlign, B + - + cubed -> B-cubed)
            is_contiguous_subword = (
                current_entity is not None
                and start_char == current_entity["end"]
                and current_entity["type"] == entity_type
            )
            # 2. Explicit continuation tag (I-Type)
            is_i_tag_continuation = (
                current_entity is not None
                and raw_tag.startswith("I-")
                and current_entity["type"] == entity_type
            )

            if is_contiguous_subword or is_i_tag_continuation:
                current_entity["end"] = end_char
                current_entity["confidences"].append(prob_val)
            else:
                if current_entity:
                    entities.append(self._build_entity_span(text, current_entity))
                current_entity = {
                    "type": entity_type,
                    "start": start_char,
                    "end": end_char,
                    "confidences": [prob_val],
                }

        if current_entity:
            entities.append(self._build_entity_span(text, current_entity))

        return clean_entity_spans(text, entities)

    def _build_entity_span(self, text: str, entity_dict: dict) -> RawEntitySpan:
        start = entity_dict["start"]
        end = entity_dict["end"]
        extracted_text = text[start:end]
        avg_conf = sum(entity_dict["confidences"]) / max(len(entity_dict["confidences"]), 1)

        assert 0 <= start < end <= len(text), f"Span out of range: [{start}:{end}] for text of {len(text)} chars"

        return RawEntitySpan(
            text=extracted_text,
            label=entity_dict["type"],
            start=start,
            end=end,
            confidence=avg_conf,
        )
