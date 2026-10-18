"""SciCo pair scorer for P3_ConceptHierarchy (DEC-ARCH-04).

Wraps `allenai/longformer-scico` (Cattan et al. 2021, the "unified" four-way model): given two
mentions with their context sentences it scores {not related, coreferent, m1 parent of m2,
m1 child of m2}. Each pair is scored in both orders and the probabilities are combined, so the
result is symmetric and carries a real score (used to rank edges when breaking DAG cycles).

The pure helpers (`mark_mention`, `window_for`, `PairScores`) are torch-free; torch and
transformers are imported lazily when the model is first used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

from app.config import get_settings
from app.utils.sentence_splitter import split_abstract_into_sentences

logger = logging.getLogger(__name__)

# Longformer pads every sequence to a multiple of its attention window (512 natively), so a short pair is
# expensive on CPU. `adaptive_window=True` instead picks the window per batch (multiples of 64): it matched
# the native window on 37-token single-sentence pairs (max probability difference < 0.001) but NOT on the
# ~190-token SciCo-style passages (max difference 0.83 on 12 real pairs, 17/10/2026), so the default is the
# native window (DEC-ARCH-09). Native costs ~1.65 s per pair (both orders) on CPU.
_WINDOW_STEP = 64
_MAX_WINDOW = 512
_MAX_LENGTH = 512

# Label order of the checkpoint (config.id2label): m1/m2 are the first/second mention in the input.
_NOT_RELATED, _COREF, _M1_PARENT, _M1_CHILD = 0, 1, 2, 3


@dataclass(frozen=True)
class PairScores:
    """Order-symmetric probabilities for a mention pair (A, B)."""

    not_related: float
    same: float
    a_parent: float  # A is the broader concept, B its narrower child
    b_parent: float  # B is the broader concept, A its narrower child

    def decide(self, same_threshold: float, parent_threshold: float) -> tuple[str, Optional[str], float]:
        """-> (label, parent, score). parent is "A" or "B" (the broader mention) for PARENT_CHILD."""
        parent_score, parent_side = (self.a_parent, "A") if self.a_parent >= self.b_parent else (self.b_parent, "B")
        is_same = self.same >= same_threshold
        is_parent = parent_score >= parent_threshold
        if is_same and (not is_parent or self.same >= parent_score):
            return "SAME_CONCEPT", None, self.same
        if is_parent:
            return "PARENT_CHILD", parent_side, parent_score
        return "NO_RELATION", None, self.not_related


def mark_mention(context: str, mention: str) -> Optional[str]:
    """Wrap the first (case-insensitive) occurrence of `mention` in `context` with <m> ... </m>.

    None when the mention does not occur in the context (the pair cannot be scored).
    """
    start = context.lower().find(mention.lower())
    if start < 0 or not mention.strip():
        return None
    end = start + len(mention)
    return f"{context[:start]}<m> {context[start:end]} </m>{context[end:]}"


@lru_cache(maxsize=1024)
def _sentences(abstract: str) -> tuple:
    return tuple(split_abstract_into_sentences(abstract))


def build_context_window(abstract: str, span: tuple[int, int]) -> Optional[str]:
    """SciCo-style passage for one mention: sentences x-1, x, x+1 of the abstract, x being the
    sentence that holds `abstract[span]`, cut (not shifted) at the abstract's first/last sentence.

    SciCo was trained on 2-3 sentence passages with the mention in the middle sentence and exactly one
    <m> ... </m> pair (Cattan et al. 2021; training-set measurement in the Phase 2 notes). The marker goes
    at the exact span, never at a string match, and the neighbouring sentences stay unmarked. The text is
    the raw abstract slice, verbatim. None when the span does not lie inside a single sentence.
    """
    start, end = span
    sentences = _sentences(abstract)
    index = next((i for i, s in enumerate(sentences) if s.start_char <= start and end <= s.end_char), None)
    if index is None or not abstract[start:end].strip():
        return None
    first, last = sentences[max(index - 1, 0)], sentences[min(index + 1, len(sentences) - 1)]
    left = abstract[first.start_char : start]
    right = abstract[end : last.end_char]
    return f"{left}<m> {abstract[start:end]} </m>{right}"


def window_for(length: int) -> int:
    """Smallest multiple of 64 that holds `length` tokens, capped at the native 512 window."""
    return min(_MAX_WINDOW, max(_WINDOW_STEP, -(-length // _WINDOW_STEP) * _WINDOW_STEP))


def combine_orders(prob_ab: Sequence[float], prob_ba: Sequence[float]) -> PairScores:
    """Merge the 4-way probabilities of (A, B) and (B, A) into one symmetric PairScores."""
    return PairScores(
        not_related=(prob_ab[_NOT_RELATED] + prob_ba[_NOT_RELATED]) / 2,
        same=(prob_ab[_COREF] + prob_ba[_COREF]) / 2,
        a_parent=(prob_ab[_M1_PARENT] + prob_ba[_M1_CHILD]) / 2,
        b_parent=(prob_ab[_M1_CHILD] + prob_ba[_M1_PARENT]) / 2,
    )


class SciCoPairScorer:
    """Singleton wrapper; the model is loaded on the first `score_pairs` call."""

    _instance: Optional[SciCoPairScorer] = None

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        adaptive_window: bool = False,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name_or_path or settings.scico_pair_model
        if not self.model_name:
            raise RuntimeError("SCICO_PAIR_MODEL is not set (expected 'repo@revision' or a local path).")
        self.batch_size = batch_size or settings.scico_batch_size
        # False (default) keeps the checkpoint's native attention window (512), as in training.
        self.adaptive_window = adaptive_window
        self._device_name = device or settings.encoder_device
        self._model = None
        self._tokenizer = None
        self._window: Optional[int] = None

    @classmethod
    def get_instance(cls, model_name_or_path: Optional[str] = None) -> SciCoPairScorer:
        if cls._instance is None or (model_name_or_path and model_name_or_path != cls._instance.model_name):
            cls._instance = cls(model_name_or_path=model_name_or_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        repo, _, revision = self.model_name.partition("@")
        revision = revision or None
        if self._device_name == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(self._device_name)
        logger.info("Loading SciCo pair model '%s' on %s", self.model_name, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).to(self._device)
        self._model.eval()
        self._start_id = self._tokenizer.convert_tokens_to_ids("<m>")
        self._end_id = self._tokenizer.convert_tokens_to_ids("</m>")
        unk = self._tokenizer.unk_token_id
        if unk in (self._start_id, self._end_id):
            raise RuntimeError(f"Tokenizer of '{self.model_name}' has no <m> / </m> tokens; not a SciCo checkpoint.")
        window = self._model.config.attention_window
        self._window = window if isinstance(window, int) else max(window)

    def _set_window(self, window: int) -> None:
        """Re-size the local attention window in place (transformers 4.x Longformer internals)."""
        if window == self._window:
            return
        try:
            layers = self._model.longformer.encoder.layer
            n_layers = len(layers)
            self._model.config.attention_window = [window] * n_layers
            for layer in layers:
                layer.attention.self.one_sided_attn_window_size = window // 2
        except AttributeError:
            logger.warning("Cannot resize the Longformer attention window; keeping %s.", self._window)
            return
        self._window = window

    def _probabilities(self, texts: list[str]) -> list[list[float]]:
        """Softmax over the 4 labels for every text (sorted by length to limit padding)."""
        import torch

        encoded = self._tokenizer(texts, truncation=True, max_length=_MAX_LENGTH)["input_ids"]
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
        results: list[Optional[list[float]]] = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            indices = order[start : start + self.batch_size]
            if self.adaptive_window:
                self._set_window(window_for(max(len(encoded[i]) for i in indices)))
            batch = self._tokenizer(
                [texts[i] for i in indices],
                padding=True,
                truncation=True,
                max_length=_MAX_LENGTH,
                return_tensors="pt",
            ).to(self._device)
            input_ids = batch["input_ids"]
            global_attention = torch.zeros_like(input_ids)
            global_attention[:, 0] = 1
            global_attention[(input_ids == self._start_id) | (input_ids == self._end_id)] = 1
            with torch.inference_mode():
                logits = self._model(
                    input_ids, attention_mask=batch["attention_mask"], global_attention_mask=global_attention
                ).logits
            for row, index in zip(torch.softmax(logits, dim=-1).cpu().tolist(), indices):
                results[index] = row
        return results  # type: ignore[return-value]

    def score_pairs_raw(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[list[float], list[float]]]:
        """Raw 4-way probabilities of every pair for the input orders (A, B) and (B, A)."""
        if not pairs:
            return []
        self._load()
        texts = [f"{a} </s></s> {b}" for a, b in pairs] + [f"{b} </s></s> {a}" for a, b in pairs]
        probabilities = self._probabilities(texts)
        n = len(pairs)
        return [(probabilities[i], probabilities[n + i]) for i in range(n)]

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[PairScores]:
        """Score pairs of marked texts (`mark_mention` / `build_context_window` output) in both orders."""
        return [combine_orders(prob_ab, prob_ba) for prob_ab, prob_ba in self.score_pairs_raw(pairs)]
