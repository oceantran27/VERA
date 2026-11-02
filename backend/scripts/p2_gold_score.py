"""Score a P2 variant against the hand-labelled gold sheet of Q04 (offline, no LLM).

    cd backend && python scripts/p2_gold_score.py app/evaluation/data/handread/p2_gold_q04.csv pred.json [extra.csv]

`pred.json` is a list of {"paper_id", "string", "p2_type", "verdict"} with verdict KEEP_TASK | KEEP_METHOD | FAMILY | REJECT:
one entry per mention the variant produced, `p2_type` being the type the extractor gave it (an extractor that keeps a
mention writes KEEP_<its type>). A gold row the variant produced no entry for counts as NONE. Rows are matched on
(paper_id, lower-cased alphanumeric string, p2_type): the same string typed both ways in one paper is two rows.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

KEEP = ("KEEP_TASK", "KEEP_METHOD")


def _key(text: str) -> str:
    """Match key: parenthesised abbreviations dropped, lower case, punctuation as spaces."""
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"\([^)]*\)", " ", text).lower()).strip()


def load_gold(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score(gold: list[dict], predictions: list[dict]) -> dict:
    """`gold` is the labelled universe (the sheet, plus extra rows labelled later for strings a variant newly produced)."""
    predicted = {(p["paper_id"], _key(p["string"]), p["p2_type"]): p["verdict"] for p in predictions}
    gold_keys = {(row["paper_id"], _key(row["string"]), row["p2_type"]) for row in gold}
    confusion: Counter = Counter()
    for row in gold:
        confusion[(row["final_verdict"], predicted.get((row["paper_id"], _key(row["string"]), row["p2_type"]), "NONE"))] += 1

    admitted = sum(n for (_, p), n in confusion.items() if p in KEEP)
    gold_keep = sum(n for (g, _), n in confusion.items() if g in KEEP)
    correct = sum(n for (g, p), n in confusion.items() if g in KEEP and g == p)
    wrong_type = sum(n for (g, p), n in confusion.items() if g in KEEP and p in KEEP and g != p)
    junk_admitted = sum(n for (g, p), n in confusion.items() if g not in KEEP and p in KEEP)
    lost = sum(n for (g, p), n in confusion.items() if g in KEEP and p not in KEEP)
    family_hit = confusion[("FAMILY", "FAMILY")]
    family_pred = sum(n for (_, p), n in confusion.items() if p == "FAMILY")
    family_gold = sum(n for (g, _), n in confusion.items() if g == "FAMILY")
    unlabeled = sorted(
        {p["string"] for p in predictions if (p["paper_id"], _key(p["string"]), p["p2_type"]) not in gold_keys and p["verdict"] in KEEP}
    )

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 3) if b else None

    return {
        "gold_rows": len(gold),
        "gold_keep": gold_keep,
        "admitted": admitted,
        "admitted_correct_type": correct,
        "precision_admitted": ratio(correct, admitted),  # admitted mentions that are a true concept of the right type
        "recall_keep": ratio(correct, gold_keep),  # true concepts that are admitted with the right type
        "junk_admitted_rate": ratio(junk_admitted, admitted),  # admitted mentions the gold rejects or calls a family
        "lost_concept_rate": ratio(lost, gold_keep),  # true concepts rejected, called a family, or not produced
        "wrong_type_rate": ratio(wrong_type, gold_keep),
        "family_precision": ratio(family_hit, family_pred),
        "family_recall": ratio(family_hit, family_gold),
        "confusion": {f"{g}->{p}": n for (g, p), n in sorted(confusion.items())},
        "produced_but_not_in_gold": len(unlabeled),
        "unlabeled_strings": unlabeled[:40],
    }


if __name__ == "__main__":
    universe = load_gold(sys.argv[1]) + (load_gold(sys.argv[3]) if len(sys.argv) > 3 else [])  # optional extra labelled rows
    result = score(universe, json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, ensure_ascii=False))
