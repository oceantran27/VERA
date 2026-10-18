"""Phase 2b step 3: write the two annotation CSVs (open them in Excel or Google Sheets).

  gold_blind.csv  -- 20% of the pairs (stratified by question), NO model columns. Label these first, without looking
                     at gold_rest.csv.
  gold_rest.csv   -- the remaining 80%, with the model's label and parent shown.

Fill the three human columns:
  my_label   SAME_CONCEPT | PARENT_CHILD | NO_RELATION
  my_parent  A or B (the BROADER mention) - only when my_label is PARENT_CHILD, else blank
  note       optional free text

Files are UTF-8 with BOM so Excel reads accents correctly. The definitions written by the
LLM are deliberately not included. See labeling_guide.md next to the CSVs.

Usage: python scripts/phase2_export_csv.py
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import (  # noqa: E402
    MAX_SAME_PAPER_SHARE,
    PHASE2_DIR,
    SEED,
    backup_once,
    is_same_paper,
    load_json,
    save_json,
)

BLIND_SHARE = 0.20
BLIND_MAX_PER_RUN = 4  # no question contributes more than this many blind pairs
BASE_COLUMNS = [
    "pair_id", "set", "entity_type",
    "mention_a", "context_a", "paper_a",
    "mention_b", "context_b", "paper_b",
]
HUMAN_COLUMNS = ["my_label", "my_parent", "note"]
MODEL_COLUMNS = ["model_label", "model_parent"]

GUIDE = """# Labeling guide (Phase 2b)

Judge the CONCEPTS the two mentions denote in their source sentences. Do not use popularity.

- SAME_CONCEPT: same concept, different wording (plural/singular, acronym vs full name,
  "X model" vs "X embedding"). Test: if searching for one would be fine returning the other
  in nearly all contexts, it is the same concept. Traps: "artificial neural networks" vs
  "neural networks" is the SAME concept, not a hierarchy.
- PARENT_CHILD: one mention is a strictly narrower variant of the other (tied to a specific
  dataset, setup, domain, subtype or checkpoint). Put A or B in my_parent = the BROADER one.
  Test: searching the broad concept would be flooded by the narrow variants.
- NO_RELATION: everything else - siblings at the same level (two different normalization
  methods), a task vs a method/representation used for it, an artifact vs the process that
  produces it, two different metrics, or simply the same topic. If unsure, use NO_RELATION and
  say why in note.
- Optional: write "sibling" in note when the two are siblings under a shared parent.
- Broken spans: the entity tagger sometimes yields fragments that are not terms ("of", "fusion of",
  ") and semi-supervised (CI"). Always write "bad-span" in note, so the extraction noise can be
  counted and those pairs can be excluded in a second report. If no concept can be recovered from
  the fragment (e.g. "of"), label NO_RELATION. If the intended concept is clear from the sentence
  (e.g. "Exact" for "Exact Match", "queries into" for "queries"), label by that concept as usual
  (decided 16/10/2026). Short real acronyms (KD, R2, ER) are valid terms.
- Order of the files: label gold_blind.csv completely first, then open gold_rest.csv.
"""


def row_for(pair: dict, with_model: bool) -> dict:
    a, b = pair["mention_a"], pair["mention_b"]
    row = {
        "pair_id": pair["pair_id"], "set": pair["set"], "entity_type": a["entity_type"],
        "mention_a": a["text"], "context_a": a["context_claim"], "paper_a": a["paper_title"],
        "mention_b": b["text"], "context_b": b["context_claim"], "paper_b": b["paper_title"],
        "my_label": "", "my_parent": "", "note": "",
    }
    if with_model:
        row["model_label"] = pair["model_label"] or ""
        row["model_parent"] = pair.get("model_parent") or ""
    return row


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def choose_blind(pairs: list[dict], rng: random.Random) -> set[str]:
    """Blind subset stratified by question: round-robin over runs, at most BLIND_MAX_PER_RUN each."""
    target = round(len(pairs) * BLIND_SHARE)
    by_run: dict[str, list[dict]] = {}
    for p in pairs:
        by_run.setdefault(p.get("run_id"), []).append(p)
    for rows in by_run.values():
        rng.shuffle(rows)
    runs = sorted(by_run, key=str)
    rng.shuffle(runs)

    max_same = int(MAX_SAME_PAPER_SHARE * target)
    same_count = 0
    taken: dict[str, int] = {run: 0 for run in runs}
    picked: list[str] = []
    progress = True
    while progress and len(picked) < target:
        progress = False
        for run in runs:
            if len(picked) >= target:
                break
            while by_run[run] and taken[run] < BLIND_MAX_PER_RUN:
                p = by_run[run].pop()
                if is_same_paper(p):
                    if same_count >= max_same:
                        continue
                    same_count += 1
                picked.append(p["pair_id"])
                taken[run] += 1
                progress = True
                break
    return set(picked)


def labeled_rows(path: Path) -> int:
    """How many rows of an annotation CSV already carry a human label."""
    if not path.exists():
        return 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return sum(1 for row in csv.DictReader(handle) if (row.get("my_label") or "").strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite CSVs even if they already hold human labels")
    args = parser.parse_args()
    done = {name: labeled_rows(PHASE2_DIR / name) for name in ("gold_blind.csv", "gold_rest.csv")}
    if any(done.values()) and not args.force:
        raise SystemExit(f"refusing to overwrite human labels {done}; the export would lose them (use --force to override)")

    rng = random.Random(SEED)
    backup_once(["gold_blind.csv", "gold_rest.csv", "csv_manifest.json", "labeling_guide.md"])
    all_pairs: list[dict] = []
    for name in ("test", "dev", "audit"):
        all_pairs += load_json(PHASE2_DIR / f"selected_{name}.json")
    blind_ids = choose_blind(all_pairs, rng)

    blind = [row_for(p, False) for p in all_pairs if p["pair_id"] in blind_ids]
    rest = [row_for(p, True) for p in all_pairs if p["pair_id"] not in blind_ids]
    rng.shuffle(blind)
    rng.shuffle(rest)

    write_csv(PHASE2_DIR / "gold_blind.csv", blind, BASE_COLUMNS + HUMAN_COLUMNS)
    write_csv(PHASE2_DIR / "gold_rest.csv", rest, BASE_COLUMNS + MODEL_COLUMNS + HUMAN_COLUMNS)
    (PHASE2_DIR / "labeling_guide.md").write_text(GUIDE, encoding="utf-8")
    save_json(PHASE2_DIR / "csv_manifest.json", {"blind_ids": sorted(blind_ids)})
    print(f"gold_blind.csv: {len(blind)} pairs | gold_rest.csv: {len(rest)} pairs | dir: {PHASE2_DIR}")


if __name__ == "__main__":
    main()
