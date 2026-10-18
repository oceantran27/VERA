"""Compare P1 role classifiers on CSAbstruct (research tooling, not on the request path).

  sentence : today's checkpoint (`SCIBERT_CSABSTRUCT_MODEL`, a DistilBERT) classifying each sentence alone
  document : the Cohan-style model trained by scripts/train_role_model.py (`--model repo@revision` or a
             local folder), reading the whole abstract

Both see the SAME sentences of the CSAbstruct split, so the micro-F1 / macro-F1 gap is the effect of the
input shape and of the training, not of sentence segmentation. Note CSAbstruct's test split holds its most
confidently labeled abstracts (README), so absolute numbers are optimistic; the 30 gold abstracts
(scripts/eval_gold30.py) are the number to report.

Needs `datasets` (pip install datasets) for CSAbstruct. Usage (from backend/):
    python scripts/eval_role_model.py --mode sentence
    python scripts/eval_role_model.py --mode document --model <user>/vera-csabstruct-doc-scibert@<commit>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy  # noqa: F401,E402

from app.services.role_inputs import LABELS, f1_summary, predict_document_roles  # noqa: E402
from train_role_model import load_csabstruct  # noqa: E402


def predict_sentence_mode(docs: list[dict], model_name: str | None) -> list[str]:
    from app.services.scibert_service import SciBERTService

    service = SciBERTService(model_name_or_path=model_name) if model_name else SciBERTService.get_instance()
    predictions: list[str] = []
    for doc in docs:
        predictions.extend(p.label for p in service.predict_roles_batch(doc["sentences"]))
    return predictions


def predict_document_mode(docs: list[dict], model_name: str) -> list[str]:
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    repo, _, revision = model_name.partition("@")
    revision = revision or None
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForTokenClassification.from_pretrained(repo, revision=revision)
    predictions: list[str] = []
    for doc in docs:
        predictions.extend(label for label, _ in predict_document_roles(model, tokenizer, doc["sentences"]))
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sentence", "document"], required=True)
    parser.add_argument("--model", default=None, help="checkpoint (repo[@revision] or folder); default: configured one")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    args = parser.parse_args()
    if args.mode == "document" and not args.model:
        parser.error("--model is required for --mode document")

    docs = load_csabstruct()[args.split]
    y_true = [label for doc in docs for label in doc["labels"]]
    y_pred = (
        predict_sentence_mode(docs, args.model) if args.mode == "sentence" else predict_document_mode(docs, args.model)
    )
    report = f1_summary(y_true, y_pred, LABELS)
    print(f"mode={args.mode} split={args.split} abstracts={len(docs)} sentences={report['n']}")
    print(f"micro-F1 {report['micro_f1']:.4f}   macro-F1 {report['macro_f1']:.4f}   (Cohan reports ~0.831 micro-F1)")
    for label, stats in report["per_class"].items():
        print(f"  {label:10} P {stats['precision']:.3f}  R {stats['recall']:.3f}  F1 {stats['f1']:.3f}  n={stats['support']}")


if __name__ == "__main__":
    main()
