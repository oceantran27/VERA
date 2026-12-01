"""Validity check of the judge panel against human labels (DEC-EVAL-40; 0 LLM calls: builds sheets and scores labels).

`build`: draws a fixed-seed, label-balanced sample per source dataset from the AttributionBench test split
(`data/benchmarks/attributionbench/test_all_subset_balanced.jsonl`, human labels `attributable` / `not attributable`) and writes one
sheet per judge (`sheet.csv`: row, sentence, cited_papers, label, note; own order) plus `key.csv` (row, id, source, human label)
that the judges never receive. `cited_papers` holds the reference text of the benchmark row, not paper abstracts.
`build-single`: the same for an existing sheet of single-cited sentences (`handread_single`).
`score`: reads the labelled sheets, maps `supported` to `attributable` and the three other labels to `not attributable`, and reports per
judge and for the majority label: balanced accuracy, recall of each class, leniency (predicted minus true supported share), Cohen kappa
with the human label, exact intervals, and the same per source dataset.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.blind_compare import LABELS, clopper_pearson, cohen_kappa, majority_label

DATA = Path("data/benchmarks/attributionbench/test_all_subset_balanced.jsonl")
MAX_REF_CHARS = 8000  # longer reference texts are left out so a batch of 20 rows fits one session


def _refs(r: dict) -> str:
    """The reference texts of a row as one string (the benchmark stores a list, sometimes as its string form)."""
    v = r["references"]
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return "\n\n---\n\n".join(v)


def _load(path: Path = DATA) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        r["references"] = _refs(r)
    return rows


def draw(per_source: int, seed: int, path: Path = DATA) -> tuple[list[dict], dict]:
    rows = [r for r in _load(path) if len(r["references"]) <= MAX_REF_CHARS]
    rng = random.Random(seed)
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["src_dataset"], r["attribution_label"])].append(r)
    sample: list[dict] = []
    for src in sorted({k[0] for k in by}):
        half = per_source // 2
        for label, n in (("attributable", per_source - half), ("not attributable", half)):
            pool = sorted(by[(src, label)], key=lambda r: r["id"])
            sample += rng.sample(pool, n)
    meta = {"eligible": len(rows), "drawn": len(sample), "per_source": per_source, "seed": seed,
            "chars_mean": sum(len(r["references"]) for r in sample) / len(sample)}
    return sample, meta


def build(per_source: int, seed: int, out_dir: str, judges: int = 3) -> dict:
    sample, meta = draw(per_source, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for j in range(1, judges + 1):
        order = list(range(len(sample)))
        random.Random(seed * 100 + j).shuffle(order)
        d = out / f"judge{j}"
        d.mkdir(exist_ok=True)
        with open(d / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f, open(d / "key.csv", "w", encoding="utf-8", newline="") as g:
            w, k = csv.writer(f), csv.writer(g)
            w.writerow(["row", "sentence", "cited_papers", "label", "note"])
            k.writerow(["row", "id", "source", "human"])
            for n, i in enumerate(order, 1):
                r = sample[i]
                w.writerow([n, r["claim"], r["references"], "", ""])
                k.writerow([n, r["id"], r["src_dataset"], r["attribution_label"]])
    return meta


def build_single(sheet: str, out_dir: str, seed: int, judges: int = 3) -> dict:
    """Judge sheets from an existing blind sheet of single-cited sentences (no label, no trace columns, own order per judge)."""
    src = list(csv.DictReader(open(Path(sheet) / "sheet.csv", encoding="utf-8-sig", newline="")))
    key = list(csv.DictReader(open(Path(sheet) / "key.csv", encoding="utf-8", newline="")))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for j in range(1, judges + 1):
        order = list(range(len(src)))
        random.Random(seed * 100 + j).shuffle(order)
        d = out / f"judge{j}"
        d.mkdir(exist_ok=True)
        with open(d / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f, open(d / "key.csv", "w", encoding="utf-8", newline="") as g:
            w, k = csv.writer(f), csv.writer(g)
            w.writerow(["row", "sentence", "cited_papers", "label", "note"])
            k.writerow(["row", "source_row", "arm", "target"])
            for n, i in enumerate(order, 1):
                w.writerow([n, src[i]["sentence"], src[i]["cited_paper"], "", ""])
                k.writerow([n, src[i]["row"], key[i]["arm"], key[i]["target"]])
    return {"rows": len(src), "judges": judges, "seed": seed}


def _scores(pairs: list[tuple[str, str]]) -> dict:
    """pairs = (human, predicted), each `attributable` or `not attributable`."""
    tp = sum(h == p == "attributable" for h, p in pairs)
    tn = sum(h == p == "not attributable" for h, p in pairs)
    pos = sum(h == "attributable" for h, _ in pairs)
    neg = len(pairs) - pos
    pred_pos = sum(p == "attributable" for _, p in pairs)
    return {
        "n": len(pairs), "balanced_accuracy": (tp / pos + tn / neg) / 2, "recall_attributable": tp / pos,
        "recall_not_attributable": tn / neg, "leniency": pred_pos / len(pairs) - pos / len(pairs),
        "kappa": cohen_kappa(pairs), "accuracy_ci95": clopper_pearson(tp + tn, len(pairs)),
    }


def score(dirs: list[str]) -> dict:
    keys, preds = None, []
    for d in dirs:
        sheet = list(csv.DictReader(open(Path(d) / "sheet.csv", encoding="utf-8-sig", newline="")))
        key = list(csv.DictReader(open(Path(d) / "key.csv", encoding="utf-8", newline="")))
        labels = [r["label"].strip() for r in sheet]
        bad = [(i + 1, l) for i, l in enumerate(labels) if l not in LABELS]
        if bad:
            raise ValueError(f"{d}: rows without a valid label: {bad[:10]}")
        mine = {k["id"]: (k["source"], k["human"], l) for k, l in zip(key, labels)}
        if keys is not None and {i: v[:2] for i, v in mine.items()} != keys:
            raise ValueError(f"{d}: the rows differ from the first sheet")
        keys = keys or {i: v[:2] for i, v in mine.items()}
        preds.append({i: v[2] for i, v in mine.items()})
    ids = sorted(keys)
    to_bin = lambda l: "attributable" if l == "supported" else "not attributable"
    series = {f"judge{j + 1}": [to_bin(p[i]) for i in ids] for j, p in enumerate(preds)}
    series["majority"] = [to_bin(majority_label([p[i] for p in preds])) for i in ids]
    out: dict = {}
    for name, pred in series.items():
        pairs = [(keys[i][1], p) for i, p in zip(ids, pred)]
        out[name] = {"all": _scores(pairs), "by_source": {
            s: _scores([(keys[i][1], p) for i, p in zip(ids, pred) if keys[i][0] == s]) for s in sorted({k[0] for k in keys.values()})}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per-source", type=int, default=75)
    b.add_argument("--seed", type=int, default=20261201)
    b.add_argument("--out-dir", default="data/benchmarks/attributionbench/judge_sheets")
    c = sub.add_parser("build-single")
    c.add_argument("--sheet", required=True, help="folder with the existing sheet.csv and key.csv of single-cited sentences")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--seed", type=int, default=20261201)
    s = sub.add_parser("score")
    s.add_argument("--dirs", nargs="+", required=True)
    a = ap.parse_args()
    if a.mode == "build":
        res = build(a.per_source, a.seed, a.out_dir)
    elif a.mode == "build-single":
        res = build_single(a.sheet, a.out_dir, a.seed)
    else:
        res = score(a.dirs)
    print(json.dumps(res, indent=2, default=list))


if __name__ == "__main__":
    main()
