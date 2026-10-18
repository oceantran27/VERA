"""Phase 2b: how the new prompt compares with the old one on the human-labeled BLIND pairs.

Reads (all from app/evaluation/data/phase2/):
  gold_blind.csv                human labels (current)
  gold_blind.v1_before_review.csv   human labels before the review edits (optional; the cleaner "blind" number)
  relabel_v2.json               new prompt output          (written by phase2_prelabel_gemini.py --relabel-selected)
  selected_*.json               old prompt output, or _before_prompt_v2/selected_*.json once --apply-relabel ran

Run ONCE after the relabel; do not tune the prompt on these pairs (they are the only independent reading).

Usage (from backend/): python scripts/phase2_relabel_report.py
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import LABELS, PHASE2_DIR, load_json  # noqa: E402
from phase2_import_csv import agreement, read_labels  # noqa: E402

SELECTED_SETS = ("test", "audit", "dev")
SPELLING = {"PARENT CHILD": "PARENT_CHILD", "UNRELATED": "NO_RELATION"}


def read_labels_lenient(path: Path) -> dict[str, dict]:
    """Same shape as read_labels, but tolerates the spelling slips of the pre-review file."""
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["my_label"].strip().upper()
            label = SPELLING.get(label, label)
            parent = row["my_parent"].strip().upper() or None
            out[row["pair_id"]] = {"label": label, "parent": parent if label == "PARENT_CHILD" else None, "note": row["note"].strip()}
    return out


def old_selected() -> dict[str, dict]:
    backup = PHASE2_DIR / "_before_prompt_v2"
    base = backup if (backup / "selected_dev.json").exists() else PHASE2_DIR
    return {p["pair_id"]: p for name in SELECTED_SETS for p in load_json(base / f"selected_{name}.json")}


def joined(human: dict[str, dict], model_of) -> list[dict]:
    """Blind pairs with the human verdict and one model's label, in the shape `agreement` expects."""
    rows = []
    for pair_id, h in human.items():
        label, parent = model_of(pair_id)
        rows.append({"pair_id": pair_id, "gold_verdict": h["label"], "parent": h["parent"], "model_label": label, "model_parent": parent})
    return rows


def fmt(a: dict) -> str:
    kappa = "n/a" if a["cohen_kappa"] is None else f"{a['cohen_kappa']:.2f}"
    direction = "n/a" if a["direction_agreement"] is None else f"{a['direction_agreement']:.0%}"
    return f"n={a['n']}  raw {a['raw_agreement']:.1%}  kappa {kappa}  direction {direction}"


def main() -> None:
    # relabel_v2.json (all 213) when it exists, else the blind-only run
    source = PHASE2_DIR / "relabel_v2.json"
    if not source.exists():
        source = PHASE2_DIR / "relabel_v2_blind.json"
    print(f"new prompt results: {source.name}")
    new = load_json(source)
    old = old_selected()
    human_now = read_labels(PHASE2_DIR / "gold_blind.csv")
    before_path = PHASE2_DIR / "gold_blind.v1_before_review.csv"
    humans = {"human labels now": human_now}
    if before_path.exists():
        humans["human labels before review"] = read_labels_lenient(before_path)

    def old_of(pid):
        return old[pid]["model_label"], old[pid].get("model_parent")

    def new_of(pid):
        return new[pid]["model_label"], new[pid]["model_parent"]

    print("== Agreement with the human on the BLIND pairs ==")
    for name, human in humans.items():
        print(f"{name}:")
        print(f"  old prompt: {fmt(agreement(joined(human, old_of)))}")
        print(f"  new prompt: {fmt(agreement(joined(human, new_of)))}")

    rows = joined(human_now, new_of)
    print("\n== Confusion, new prompt (rows = human now, cols = model) ==")
    print(f"{'':14}" + "".join(f"{label:>14}" for label in LABELS))
    for h in LABELS:
        print(f"{h:14}" + "".join(f"{sum(r['gold_verdict'] == h and r['model_label'] == m for r in rows):>14}" for m in LABELS))
    for label in LABELS:
        hit = sum(r["gold_verdict"] == label == r["model_label"] for r in rows)
        print(f"{label}: model precision {hit / max(1, sum(r['model_label'] == label for r in rows)):.2f}, recall {hit / max(1, sum(r['gold_verdict'] == label for r in rows)):.2f}")

    print("\n== Span detection vs the author's bad-span notes (blind pairs) ==")
    flagged = {pid for pid in human_now if any(new[pid][f"model_span_{s}"]["status"] != "OK" for s in "ab")}
    noted = {pid for pid, h in human_now.items() if "bad-span" in h["note"].lower()}
    print(f"author bad-span: {len(noted)} | model flagged: {len(flagged)} | both: {len(noted & flagged)}")
    print(f"  author only (missed by the model): {sorted(noted - flagged)}")
    print(f"  model only (not noted by the author): {sorted(flagged - noted)}")

    print("\n== Over-triggering: model says UNRECOVERABLE, author labeled a real relation ==")
    over = [
        pid for pid, h in human_now.items()
        if h["label"] != "NO_RELATION" and any(new[pid][f"model_span_{s}"]["status"] == "FRAGMENT_UNRECOVERABLE" for s in "ab")
    ]
    print(f"{len(over)}: {sorted(over)}")

    print("\n== All relabeled pairs ==")
    print("label old:", dict(Counter(old[pid]["model_label"] for pid in new)))
    print("label new:", dict(Counter(r["model_label"] for r in new.values())))
    spans = Counter(r[f"model_span_{s}"]["status"] for r in new.values() for s in "ab")
    print("span statuses:", dict(spans))
    print("confidence:", dict(Counter(r["model_confidence"] for r in new.values())))
    soft = [pid for pid, r in new.items() if r["model_soft_violations"]]
    print(f"answers breaking a prompt rule: {len(soft)}/{len(new)}", Counter(v for pid in soft for v in new[pid]["model_soft_violations"]).most_common(5))

    print("\n== Disagreements on blind pairs, new prompt ==")
    for r in rows:
        if r["gold_verdict"] != r["model_label"] or (r["gold_verdict"] == "PARENT_CHILD" and r["parent"] != r["model_parent"]):
            print(f"{r['pair_id']:10} human={r['gold_verdict']}/{r['parent']}  model={r['model_label']}/{r['model_parent']}")


if __name__ == "__main__":
    main()
