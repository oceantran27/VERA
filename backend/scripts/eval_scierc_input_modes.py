"""Evaluate the P2 SciERC tagger on the SciERC test split under different input granularities.

Research tooling (not on the request path). Question it answers: does feeding the tagger the whole
abstract, a single sentence, or a sentence with +-k neighbouring sentences change entity F1?

  whole : one call per abstract
  sent  : one call per sentence
  win1  : sentence plus 1 sentence on each side (context only)
  win3  : sentence plus 3 sentences on each side (context only)

Gold sentence boundaries come from the dataset so the comparison isolates the input granularity from
the quality of our sentence splitter. A predicted span only counts if it lies inside the target
sentence (same rule for every mode). Scores are strict (span + type) micro P/R/F1, reported with and
without `clean_entity_spans`, for all 6 SciERC types and for the 3 types P3 uses.

Needs data/scierc/test.json (fetched by scripts/explore_scierc_dataset.py).

Usage (from backend/):
    python scripts/eval_scierc_input_modes.py [--limit-docs N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy  # noqa: F401,E402  # keep import order stable with the other scripts

from app.services import scierc_service  # noqa: E402
from app.services.scierc_service import RawEntitySpan, SciERCService  # noqa: E402

TEST_PATH = Path("data/scierc/test.json")
P3_TYPES = {"Task", "Method", "Metric"}
PTB = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}", "``": '"', "''": '"'}
MODES = {"whole": None, "sent": 0, "win1": 1, "win3": 3}


def build_document(doc: dict) -> tuple[str, list[tuple[int, int]], list[set[tuple[int, int, str]]]]:
    """Return (text, per-sentence (start, end) char ranges, per-sentence gold {(start, end, label)})."""
    text = ""
    token_chars: list[tuple[int, int]] = []
    sent_ranges: list[tuple[int, int]] = []
    for sentence in doc["sentences"]:
        if text:
            text += " "
        sent_start = len(text)
        for i, token in enumerate(sentence):
            if i:
                text += " "
            token = PTB.get(token, token)
            token_chars.append((len(text), len(text) + len(token)))
            text += token
        sent_ranges.append((sent_start, len(text)))
    gold: list[set[tuple[int, int, str]]] = []
    for sent_ner in doc["ner"]:
        gold.append({(token_chars[s][0], token_chars[e][1], label) for s, e, label in sent_ner})
    return text, sent_ranges, gold


def raw_spans(service: SciERCService, text: str) -> list[RawEntitySpan]:
    original = scierc_service.clean_entity_spans
    scierc_service.clean_entity_spans = lambda _text, spans: list(spans)  # tagger output before cleaning
    try:
        return service.extract_entities(text)
    finally:
        scierc_service.clean_entity_spans = original


def predict(service, text, sent_ranges, idx, mode, whole_cache):
    """Return (raw, cleaned) sets of (start, end, label) for sentence idx, in document coordinates."""
    k = MODES[mode]
    if k is None:
        lo, hi = 0, len(text)
        window_text, raw = text, whole_cache["raw"]
    else:
        lo = sent_ranges[max(0, idx - k)][0]
        hi = sent_ranges[min(len(sent_ranges) - 1, idx + k)][1]
        window_text = text[lo:hi]
        raw = raw_spans(service, window_text)
    cleaned = scierc_service.clean_entity_spans(window_text, raw)
    s0, s1 = sent_ranges[idx]

    def inside(spans):
        return {(e.start + lo, e.end + lo, e.label) for e in spans if e.start + lo >= s0 and e.end + lo <= s1}

    return inside(raw), inside(cleaned)


def prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-docs", type=int, default=None)
    args = parser.parse_args()

    docs = [json.loads(line) for line in TEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit_docs:
        docs = docs[: args.limit_docs]
    service = SciERCService.get_instance()
    print(f"model: {service.model_name}\ndocs: {len(docs)}")

    # counts[(mode, variant, scope)] = [tp, n_pred, n_gold]; scope in {all, p3}; strict = span + type
    counts: dict[tuple, list[int]] = {}
    span_only: dict[tuple, list[int]] = {}
    per_doc: list[dict[tuple, list[int]]] = []  # for the paired bootstrap over documents
    n_sent = 0
    for doc in docs:
        doc_counts: dict[tuple, list[int]] = {}
        per_doc.append(doc_counts)
        text, sent_ranges, gold = build_document(doc)
        whole_cache = {"raw": raw_spans(service, text)}
        for idx in range(len(sent_ranges)):
            n_sent += 1
            for mode in MODES:
                raw, cleaned = predict(service, text, sent_ranges, idx, mode, whole_cache)
                for variant, pred in (("raw", raw), ("clean", cleaned)):
                    for scope, types in (("all", None), ("p3", P3_TYPES)):
                        g = {x for x in gold[idx] if types is None or x[2] in types}
                        p = {x for x in pred if types is None or x[2] in types}
                        c = counts.setdefault((mode, variant, scope), [0, 0, 0])
                        d = doc_counts.setdefault((mode, variant, scope), [0, 0, 0])
                        for acc in (c, d):
                            acc[0] += len(p & g)
                            acc[1] += len(p)
                            acc[2] += len(g)
                        gs, ps = {(a, b) for a, b, _ in g}, {(a, b) for a, b, _ in p}
                        c2 = span_only.setdefault((mode, variant, scope), [0, 0, 0])
                        c2[0] += len(ps & gs)
                        c2[1] += len(ps)
                        c2[2] += len(gs)
    print(f"sentences: {n_sent}\n")
    print("strict (span+type) micro P / R / F1, then span-only F1")
    for scope in ("all", "p3"):
        print(f"\n== types: {scope}")
        print(f"{'mode':6} {'variant':6} {'P':>6} {'R':>6} {'F1':>6} {'spanF1':>7}  (pred / gold)")
        for mode in MODES:
            for variant in ("raw", "clean"):
                tp, npred, ngold = counts[(mode, variant, scope)]
                p, r, f = prf(tp, npred, ngold)
                sp = prf(*span_only[(mode, variant, scope)])[2]
                print(f"{mode:6} {variant:6} {p:6.1%} {r:6.1%} {f:6.1%} {sp:7.1%}  ({npred} / {ngold})")
    bootstrap(per_doc)


def bootstrap(per_doc: list[dict[tuple, list[int]]], n_boot: int = 2000, seed: int = 17) -> None:
    """Paired bootstrap over documents: F1(mode) - F1(whole), strict, cleaned output."""
    import random

    rng = random.Random(seed)
    print()
    print("paired bootstrap over documents (strict F1 difference vs `whole`, cleaned output, 95% CI)")
    for scope in ("all", "p3"):
        for mode in ("sent", "win1", "win3"):
            diffs = []
            for _ in range(n_boot):
                sample = [per_doc[rng.randrange(len(per_doc))] for _ in per_doc]
                f = {}
                for m in ("whole", mode):
                    tp = sum(d[(m, "clean", scope)][0] for d in sample)
                    npred = sum(d[(m, "clean", scope)][1] for d in sample)
                    ngold = sum(d[(m, "clean", scope)][2] for d in sample)
                    f[m] = prf(tp, npred, ngold)[2]
                diffs.append(f[mode] - f["whole"])
            diffs.sort()
            lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
            mean = sum(diffs) / len(diffs)
            print(f"  {scope:3} {mode:5} - whole: {mean * 100:+.1f} pts  CI [{lo * 100:+.1f}, {hi * 100:+.1f}]")


if __name__ == "__main__":
    main()
