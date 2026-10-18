"""Phase 2b step 4: read the labeled CSVs back into the gold JSON files.

Writes (in app/evaluation/data/):
  concept_alignment_p3_dev.json    concept_alignment_p3_test.json    concept_alignment_p3_audit.json
and prints (a) human-vs-model agreement on the BLIND subset (the only unbiased reading) and on
the rest, and (b) the audit result: the share of pairs in the dropped 0.75-0.85 band that hold
a real relation, i.e. what the 0.85 blocking cut throws away.

Usage: python scripts/phase2_import_csv.py
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import DATA_DIR, LABELS, PHASE2_DIR, load_json, save_json  # noqa: E402


def read_labels(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line_no, row in enumerate(csv.DictReader(handle), start=2):
            label = row["my_label"].strip().upper()
            parent = row["my_parent"].strip().upper()
            where = f"{path.name} line {line_no} ({row['pair_id']})"
            if label not in LABELS:
                raise ValueError(f"{where}: my_label must be one of {LABELS}, got {row['my_label']!r}")
            if label == "PARENT_CHILD" and parent not in ("A", "B"):
                raise ValueError(f"{where}: PARENT_CHILD needs my_parent = A or B")
            if label != "PARENT_CHILD" and parent:
                raise ValueError(f"{where}: my_parent must be blank unless PARENT_CHILD")
            out[row["pair_id"]] = {"label": label, "parent": parent or None, "note": row["note"].strip()}
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[l] * cb[l] for l in LABELS) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def agreement(pairs: list[dict]) -> dict:
    human = [p["gold_verdict"] for p in pairs]
    model = [p["model_label"] for p in pairs]
    both_parent = [p for p in pairs if p["gold_verdict"] == p["model_label"] == "PARENT_CHILD"]
    return {
        "n": len(pairs),
        "raw_agreement": sum(h == m for h, m in zip(human, model)) / len(pairs) if pairs else None,
        "cohen_kappa": cohen_kappa(human, model),
        "direction_agreement": (
            sum(p["parent"] == p["model_parent"] for p in both_parent) / len(both_parent) if both_parent else None
        ),
    }


def main() -> None:
    labels = read_labels(PHASE2_DIR / "gold_blind.csv") | read_labels(PHASE2_DIR / "gold_rest.csv")
    blind_ids = set(load_json(PHASE2_DIR / "csv_manifest.json")["blind_ids"])

    gold: dict[str, list[dict]] = {}
    for name in ("dev", "test", "audit"):
        rows = []
        for pair in load_json(PHASE2_DIR / f"selected_{name}.json"):
            human = labels[pair["pair_id"]]
            rows.append(
                {
                    **pair,
                    "entity_type": pair["mention_a"]["entity_type"],
                    "gold_verdict": human["label"],
                    "parent": human["parent"],
                    "annotator_note": human["note"],
                    "blind": pair["pair_id"] in blind_ids,
                }
            )
        gold[name] = rows
        save_json(DATA_DIR / f"concept_alignment_p3_{name}.json", rows)
        print(f"{name}: {len(rows)} pairs, gold labels {dict(Counter(r['gold_verdict'] for r in rows))}")

    every = [p for rows in gold.values() for p in rows]
    print("agreement human vs model, BLIND subset:", agreement([p for p in every if p["blind"]]))
    print("agreement human vs model, rest (not independent, model label was visible):",
          agreement([p for p in every if not p["blind"]]))

    bad = sum("bad-span" in p["annotator_note"].lower() for p in every)
    print(f"pairs flagged bad-span (broken entity span in at least one mention): {bad}/{len(every)}")

    audit = gold["audit"]
    kept = sum(p["gold_verdict"] != "NO_RELATION" for p in audit)
    print(f"audit of the dropped 0.75-0.85 band: {kept}/{len(audit)} pairs hold a relation "
          f"{dict(Counter(p['gold_verdict'] for p in audit))}")


if __name__ == "__main__":
    main()
