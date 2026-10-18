"""Score P1 (sentence roles) and P2 (entity spans) on the hand-built 30-abstract gold set (DEC-EVAL-02).

Needs app/evaluation/data/gold30/gold30.json from `python scripts/gold30_build.py import`.

P1: Macro-F1, Micro-F1 and per-class P/R/F1 for the configured per-sentence checkpoint and, with
    --role-model repo[@revision], for the document-level (Cohan) model.
P2: strict (span + type) and relaxed (same type, any overlap) micro P/R/F1 with a 95% bootstrap CI over
    abstracts, for the 6 SciERC types and the 3 types P3 uses, for each --windows setting
    (0 = sentence alone, 1 = +-1 sentence of context, ...; `whole` = the whole abstract in one call).

Caveat to state in the thesis: the P2 gold was corrected from this tagger's own suggestions, so P2 scores
can flatter it; the P1 gold was labeled from scratch.

Usage (from backend/):
    python scripts/eval_gold30.py [--windows whole 0 1] [--role-model <repo>@<revision>]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy  # noqa: F401,E402

from app.services.role_inputs import LABELS, f1_summary, predict_document_roles  # noqa: E402

GOLD_PATH = Path("app/evaluation/data/gold30/gold30.json")
P3_TYPES = {"Task", "Method", "Metric"}


class _Sentence:
    def __init__(self, start: int, end: int) -> None:
        self.start_char, self.end_char = start, end


def prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def count_matches(pred: list[tuple[int, int, str]], gold: list[tuple[int, int, str]]) -> tuple[int, int]:
    """Return (strict TP, relaxed TP). Relaxed = same type and any character overlap, one-to-one."""
    strict = len(set(pred) & set(gold))
    used: set[int] = set()
    relaxed = 0
    for ps, pe, pt in sorted(pred):
        best, best_overlap = None, 0
        for j, (gs, ge, gt) in enumerate(gold):
            if j in used or gt != pt:
                continue
            overlap = min(pe, ge) - max(ps, gs)
            if overlap > best_overlap:
                best, best_overlap = j, overlap
        if best is not None:
            used.add(best)
            relaxed += 1
    return strict, relaxed


def predict_p2(service, doc: dict, setting: str) -> list[tuple[int, int, str]]:
    sentences = [_Sentence(s["start"], s["end"]) for s in doc["sentences"]]
    if setting == "whole":
        out = []
        for e in service.extract_entities(doc["abstract"]):
            if any(s.start_char <= e.start and e.end <= s.end_char for s in sentences):
                out.append((e.start, e.end, e.label))
        return out
    spans = service.extract_entities_in_sentences(doc["abstract"], sentences, window=int(setting))
    return [(e.start, e.end, e.label) for e in spans]


def eval_p2(gold: list[dict], settings: list[str], n_boot: int = 1000, seed: int = 17) -> None:
    from app.services.scierc_service import SciERCService

    service = SciERCService.get_instance()
    print(f"\nP2 model: {service.model_name}")
    rng = random.Random(seed)
    for setting in settings:
        per_doc = []
        for doc in gold:
            pred = predict_p2(service, doc, setting)
            truth = [(e["start"], e["end"], e["type"]) for e in doc["entities"]]
            row = {}
            for scope, keep in (("all", None), ("p3", P3_TYPES)):
                p = [x for x in pred if keep is None or x[2] in keep]
                g = [x for x in truth if keep is None or x[2] in keep]
                strict, relaxed = count_matches(p, g)
                row[scope] = (strict, relaxed, len(p), len(g))
            per_doc.append(row)
        label = "whole abstract" if setting == "whole" else f"sentence, window +-{setting}"
        print(f"\n== input: {label}")
        for scope in ("all", "p3"):
            for name, idx in (("strict", 0), ("relaxed", 1)):
                def f1_of(sample):
                    tp = sum(d[scope][idx] for d in sample)
                    return prf(tp, sum(d[scope][2] for d in sample), sum(d[scope][3] for d in sample))
                p, r, f = f1_of(per_doc)
                boots = sorted(f1_of([per_doc[rng.randrange(len(per_doc))] for _ in per_doc])[2] for _ in range(n_boot))
                lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
                pred_total = sum(d[scope][2] for d in per_doc)
                gold_total = sum(d[scope][3] for d in per_doc)
                print(f"  {scope:3} {name:7} P {p:6.1%} R {r:6.1%} F1 {f:6.1%}  95% CI [{lo:.1%}, {hi:.1%}]  (pred {pred_total} / gold {gold_total})")


def print_p1(title: str, y_true: list[str], y_pred: list[str]) -> None:
    report = f1_summary(y_true, y_pred, LABELS)
    print(f"\n== P1 {title}: n={report['n']}  Micro-F1 {report['micro_f1']:.4f}  Macro-F1 {report['macro_f1']:.4f}")
    for label, s in report["per_class"].items():
        print(f"  {label:10} P {s['precision']:.3f}  R {s['recall']:.3f}  F1 {s['f1']:.3f}  n={s['support']}")


def eval_p1(gold: list[dict], role_model: Optional[str]) -> None:
    from app.services.scibert_service import SciBERTService

    y_true = [s["role"] for doc in gold for s in doc["sentences"]]
    service = SciBERTService.get_instance()
    y_sent = [p.label for doc in gold for p in service.predict_roles_batch([s["text"] for s in doc["sentences"]])]
    print_p1(f"per-sentence ({service.model_name})", y_true, y_sent)

    if role_model:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        repo, _, revision = role_model.partition("@")
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision or None)
        model = AutoModelForTokenClassification.from_pretrained(repo, revision=revision or None)
        y_doc = [
            label
            for doc in gold
            for label, _ in predict_document_roles(model, tokenizer, [s["text"] for s in doc["sentences"]])
        ]
        print_p1(f"document-level ({role_model})", y_true, y_doc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(GOLD_PATH))
    parser.add_argument("--windows", nargs="+", default=["whole", "0", "1"])
    parser.add_argument("--role-model", default=None)
    parser.add_argument("--skip-p1", action="store_true")
    parser.add_argument("--skip-p2", action="store_true")
    args = parser.parse_args()

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    print(f"gold: {len(gold)} abstracts, {sum(len(d['sentences']) for d in gold)} sentences, {sum(len(d['entities']) for d in gold)} entities")
    if not args.skip_p1:
        eval_p1(gold, args.role_model)
    if not args.skip_p2:
        eval_p2(gold, args.windows)


if __name__ == "__main__":
    main()
