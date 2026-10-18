"""Input construction and inference for document-level rhetorical role classification (P1).

Follows Cohan et al. 2019, "Pretrained Language Models for Sequential Sentence Classification"
(arXiv 1909.04054): every sentence of an abstract goes into ONE sequence,
`[CLS] s1 [SEP] s2 [SEP] ... sn [SEP]`, and each sentence is classified from the encoding of its own
`[SEP]` token. Long abstracts are split by recursive bisection into chunks of at most 10 sentences.

The model is a plain `BertForTokenClassification` whose labels are `-100` everywhere except at the
`[SEP]` positions, so it trains, saves and loads with the standard Hugging Face API.

Kept free of `app.config` and of module-level torch/transformers imports so this single file can be
copied to Colab next to scripts/train_role_model.py.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, TypeVar

T = TypeVar("T")

# Order follows RhetoricalType / the CSAbstruct label set used by VERA.
LABELS = ["BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER"]
# allenai/csabstruct (Hugging Face) stores ClassLabel names in alphabetical order.
DATASET_LABEL_ORDER = ["background", "method", "objective", "other", "result"]
IGNORE_INDEX = -100
MAX_SENTENCES = 10
MAX_LENGTH = 512


def dataset_label_to_vera(label: int | str) -> str:
    """Map a CSAbstruct label (class index or name) to the VERA label name."""
    name = DATASET_LABEL_ORDER[label] if isinstance(label, int) else str(label).strip().lower()
    upper = name.upper()
    if upper not in LABELS:
        raise ValueError(f"Unknown CSAbstruct label: {label!r}")
    return upper


def split_into_chunks(items: Sequence[T], max_items: int = MAX_SENTENCES) -> list[list[T]]:
    """Recursively bisect `items` until every piece has at most `max_items` (order preserved)."""
    if max_items < 1:
        raise ValueError("max_items must be >= 1")
    if len(items) <= max_items:
        return [list(items)]
    mid = len(items) // 2
    return split_into_chunks(items[:mid], max_items) + split_into_chunks(items[mid:], max_items)


def build_chunk_inputs(
    tokenizer: Any,
    sentences: Sequence[str],
    labels: Optional[Sequence[int]] = None,
    max_length: int = MAX_LENGTH,
) -> dict[str, list[int]]:
    """Build one `[CLS] s1 [SEP] ... sn [SEP]` sequence.

    If the sequence would exceed `max_length`, the longest sentences are shortened first, one token
    at a time, so every sentence keeps its own `[SEP]`. `labels` are class indices (0..4 in LABELS
    order); the result's `labels` are IGNORE_INDEX except at each sentence's `[SEP]`.
    """
    n = len(sentences)
    if n + 1 > max_length:
        raise ValueError(f"{n} sentences cannot fit in {max_length} tokens")
    if labels is not None and len(labels) != n:
        raise ValueError("labels must have one entry per sentence")

    pieces = [list(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sentences]
    total = 1 + sum(len(p) + 1 for p in pieces)
    while total > max_length:
        longest = max(range(n), key=lambda i: len(pieces[i]))
        pieces[longest].pop()
        total -= 1

    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    input_ids = [cls_id]
    sep_positions: list[int] = []
    for piece in pieces:
        input_ids.extend(piece)
        input_ids.append(sep_id)
        sep_positions.append(len(input_ids) - 1)

    out_labels = [IGNORE_INDEX] * len(input_ids)
    if labels is not None:
        for pos, label in zip(sep_positions, labels):
            out_labels[pos] = int(label)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "token_type_ids": [0] * len(input_ids),
        "labels": out_labels,
        "sep_positions": sep_positions,
    }


def chunk_document(
    tokenizer: Any,
    sentences: Sequence[str],
    labels: Optional[Sequence[int]] = None,
    max_sentences: int = MAX_SENTENCES,
    max_length: int = MAX_LENGTH,
) -> list[dict[str, Any]]:
    """Split a document into chunks and build the inputs of each; `sentence_indices` maps back."""
    chunks = []
    for part in split_into_chunks(list(range(len(sentences))), max_sentences):
        idx = list(part)
        item = build_chunk_inputs(
            tokenizer,
            [sentences[i] for i in idx],
            None if labels is None else [labels[i] for i in idx],
            max_length,
        )
        item["sentence_indices"] = idx
        chunks.append(item)
    return chunks


def pad_batch(items: Sequence[dict[str, Any]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch of chunk inputs to the longest sequence."""
    width = max(len(item["input_ids"]) for item in items)

    def pad(values: list[int], fill: int) -> list[int]:
        return values + [fill] * (width - len(values))

    return {
        "input_ids": [pad(item["input_ids"], pad_id) for item in items],
        "attention_mask": [pad(item["attention_mask"], 0) for item in items],
        "token_type_ids": [pad(item["token_type_ids"], 0) for item in items],
        "labels": [pad(item["labels"], IGNORE_INDEX) for item in items],
    }


def predict_document_roles(
    model: Any,
    tokenizer: Any,
    sentences: Sequence[str],
    max_sentences: int = MAX_SENTENCES,
    max_length: int = MAX_LENGTH,
    batch_size: int = 8,
) -> list[tuple[str, float]]:
    """Classify every sentence of one document; returns (LABEL, confidence) in sentence order."""
    import torch  # local import keeps the module importable without torch

    if not sentences:
        return []
    device = next(model.parameters()).device
    id2label = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
    chunks = chunk_document(tokenizer, sentences, None, max_sentences, max_length)
    results: list[Optional[tuple[str, float]]] = [None] * len(sentences)

    model.eval()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        padded = pad_batch(batch, tokenizer.pad_token_id)
        tensors = {k: torch.tensor(v, device=device) for k, v in padded.items() if k != "labels"}
        with torch.no_grad():
            probs = torch.softmax(model(**tensors).logits, dim=-1)
        for row, chunk in enumerate(batch):
            for pos, sent_idx in zip(chunk["sep_positions"], chunk["sentence_indices"]):
                conf, pred = probs[row, pos].max(dim=-1)
                results[sent_idx] = (id2label[int(pred)], float(conf))
    return [r for r in results if r is not None]


def f1_summary(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> dict[str, Any]:
    """Micro-F1 (equals accuracy for single-label data), macro-F1 and per-class P/R/F1."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    per_class = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        n_pred = sum(1 for p in y_pred if p == label)
        n_gold = sum(1 for t in y_true if t == label)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": n_gold}
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    present = [label for label in labels if per_class[label]["support"] > 0]
    return {
        "micro_f1": correct / len(y_true) if y_true else 0.0,
        "macro_f1": sum(per_class[label]["f1"] for label in present) / len(present) if present else 0.0,
        "per_class": per_class,
        "n": len(y_true),
    }
