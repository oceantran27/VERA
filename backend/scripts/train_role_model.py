"""Train the document-level rhetorical role classifier of P1 (DEC-MODEL-08, Cohan et al. 2019).

SciBERT reads a whole abstract as `[CLS] s1 [SEP] s2 [SEP] ...` and classifies each sentence from its
own `[SEP]` token (arXiv 1909.04054). Implemented as `BertForTokenClassification` with labels only at
`[SEP]` positions (see app/services/role_inputs.py), so the result saves/loads/pushes with the plain
Hugging Face API. Target: ~83.1 micro-F1 on CSAbstruct test (Cohan et al., Table 3, mean of 3 seeds).

Run on Colab (GPU runtime). Only two repo files are needed:
    backend/app/services/role_inputs.py   and   backend/scripts/train_role_model.py
    !pip install -q transformers datasets
    !python train_role_model.py --seeds 0 1 2 --out role_model \\
        --push-to-hub <your-hf-user>/vera-csabstruct-doc-scibert     # log in first: huggingface_hub.login()
The script never reads or stores a token; the push uses whatever login the notebook already has.

Local smoke test (no network, tiny random model, CPU):
    python scripts/train_role_model.py --smoke
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "app" / "services"):
    sys.path.insert(0, str(candidate))

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForTokenClassification,
    AutoTokenizer,
    BertConfig,
    BertForTokenClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from role_inputs import (  # noqa: E402
    LABELS,
    chunk_document,
    dataset_label_to_vera,
    f1_summary,
    pad_batch,
    predict_document_roles,
)

BASE_MODEL = "allenai/scibert_scivocab_uncased"


def load_csabstruct() -> dict[str, list[dict]]:
    """CSAbstruct from the Hugging Face hub as {split: [{"sentences": [...], "labels": [VERA names]}]}."""
    from datasets import load_dataset  # imported here: only needed (and installed) on Colab

    dataset = load_dataset("allenai/csabstruct")
    names = dataset["train"].features["labels"].feature.names
    return {
        split: [
            {
                "sentences": list(row["sentences"]),
                "labels": [dataset_label_to_vera(names[i]) for i in row["labels"]],
            }
            for row in dataset[split]
        ]
        for split in ("train", "validation", "test")
    }


def docs_to_chunks(tokenizer, docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        ids = [LABELS.index(label) for label in doc["labels"]]
        chunks.extend(chunk_document(tokenizer, doc["sentences"], ids))
    return chunks


def evaluate(model, tokenizer, docs: list[dict]) -> dict:
    y_true, y_pred = [], []
    for doc in docs:
        predictions = predict_document_roles(model, tokenizer, doc["sentences"])
        y_true.extend(doc["labels"])
        y_pred.extend(label for label, _ in predictions)
    return f1_summary(y_true, y_pred)


def train_one_seed(args, seed: int, tokenizer, model, train_chunks, dev_docs, test_docs, device) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    model.to(device)

    steps_per_epoch = max(1, len(train_chunks) // (args.batch_docs * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best = {"dev_micro_f1": -1.0}
    best_state = None
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_chunks)))
        random.shuffle(order)
        batches = [order[i : i + args.batch_docs] for i in range(0, len(order), args.batch_docs)]
        for b, batch_idx in enumerate(batches):
            padded = pad_batch([train_chunks[i] for i in batch_idx], tokenizer.pad_token_id)
            tensors = {k: torch.tensor(v, device=device) for k, v in padded.items()}
            loss = model(**tensors).loss / args.grad_accum
            loss.backward()
            if (b + 1) % args.grad_accum == 0 or b + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if args.smoke and step >= 2:
                    break
        dev = evaluate(model, tokenizer, dev_docs)
        print(f"seed {seed} epoch {epoch}: loss {loss.item() * args.grad_accum:.4f}  dev micro-F1 {dev['micro_f1']:.4f}  macro-F1 {dev['macro_f1']:.4f}", flush=True)
        if dev["micro_f1"] > best["dev_micro_f1"]:
            best = {"dev_micro_f1": dev["micro_f1"], "dev_macro_f1": dev["macro_f1"], "epoch": epoch}
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if args.smoke and step >= 2:
            break

    model.load_state_dict(best_state)
    test = evaluate(model, tokenizer, test_docs)
    best.update({"seed": seed, "test_micro_f1": test["micro_f1"], "test_macro_f1": test["macro_f1"], "test": test})
    return {"summary": best, "state": best_state}


def new_model(base: str):
    return AutoModelForTokenClassification.from_pretrained(
        base,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    )


def tiny_setup(tmp: str):
    """Tiny random BERT + whitespace vocab so --smoke needs no download."""
    words = "we propose a new method for text classification . it works well on many tasks and is fast".split()
    vocab = Path(tmp) / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=512,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    docs = []
    rng = random.Random(0)
    for _ in range(24):
        n = rng.randint(3, 14)
        docs.append(
            {
                "sentences": [" ".join(rng.choices(words, k=rng.randint(3, 8))) for _ in range(n)],
                "labels": [rng.choice(LABELS) for _ in range(n)],
            }
        )
    return tokenizer, BertForTokenClassification(config), {"train": docs[:16], "validation": docs[16:20], "test": docs[20:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-docs", type=int, default=4, help="chunks per forward pass")
    parser.add_argument("--grad-accum", type=int, default=8, help="effective batch = batch-docs * grad-accum (32)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="role_model")
    parser.add_argument("--push-to-hub", default=None, help="private repo id, e.g. user/vera-csabstruct-doc-scibert")
    parser.add_argument("--smoke", action="store_true", help="2 optimizer steps on a tiny random model, no network")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    with tempfile.TemporaryDirectory() as tmp:
        if args.smoke:
            tokenizer, _, data = tiny_setup(tmp)
            args.epochs, args.batch_docs, args.grad_accum, args.seeds = 1, 2, 2, [0]
            make_model = lambda: tiny_setup(tmp)[1]  # noqa: E731
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.base)
            data = load_csabstruct()
            make_model = lambda: new_model(args.base)  # noqa: E731

        train_chunks = docs_to_chunks(tokenizer, data["train"])
        print(f"train: {len(data['train'])} abstracts -> {len(train_chunks)} chunks")

        runs = []
        for seed in args.seeds:
            result = train_one_seed(args, seed, tokenizer, make_model(), train_chunks, data["validation"], data["test"], device)
            runs.append(result)
            s = result["summary"]
            print(f"== seed {seed}: best epoch {s['epoch']}  test micro-F1 {s['test_micro_f1']:.4f}  macro-F1 {s['test_macro_f1']:.4f}", flush=True)

        micro = [r["summary"]["test_micro_f1"] for r in runs]
        macro = [r["summary"]["test_macro_f1"] for r in runs]
        print(f"\nCSAbstruct test over {len(runs)} seeds: micro-F1 {sum(micro) / len(micro):.4f} (Cohan: ~0.831)  macro-F1 {sum(macro) / len(macro):.4f}")
        for label, stats in runs[0]["summary"]["test"]["per_class"].items():
            print(f"  {label:10} P {stats['precision']:.3f}  R {stats['recall']:.3f}  F1 {stats['f1']:.3f}  (seed {runs[0]['summary']['seed']}, n={stats['support']})")

        if args.smoke:
            print("smoke OK")
            return

        best = max(runs, key=lambda r: r["summary"]["dev_micro_f1"])
        model = make_model()
        model.load_state_dict(best["state"])
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        print(f"saved best-dev seed {best['summary']['seed']} to {args.out}/")
        if args.push_to_hub:
            model.push_to_hub(args.push_to_hub, private=True)
            tokenizer.push_to_hub(args.push_to_hub, private=True)
            print(f"pushed to {args.push_to_hub} (private); pin the commit hash printed by the Hub when configuring VERA")


if __name__ == "__main__":
    main()
