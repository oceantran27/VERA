"""Targeted verification script for prompt changes:
- P0c Prompt v6: Intra-Abstract Anaphora & Reference Resolution
- P2 Mentions Prompt v8: Multi-unit decay, Broad concept blindspot, Subject neglect, Boundary inflation

Runs targeted LLM calls on the exact 10 papers containing the diagnosed issues from sheet_seed1.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.models import Paper, SentenceUnit
from app.services.sentence_mentions import extract_mentions, MENTIONS_PROMPT_VERSION
from app.services.sentence_units import decompose_abstract, UNITS_PROMPT_VERSION
from app.utils.sentence_splitter import split_abstract_into_sentences

DATA_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "handread"
PAPERS_FILE = DATA_DIR / "papers.json"
UNITS_FILE = DATA_DIR / "units.json"
RESULTS_FILE = DATA_DIR / "case_verification_results.json"

TARGET_P0C_PAPERS = ["1703.03078v3", "2110.08122v3"]

TARGET_P2_PAPERS = [
    "6eb5f6ecf19879ac2a78d2b3367e0881f2708417",
    "2204.08326v1",
    "e0056a731c5170202e62d77d9d27853f0a4b8725",
    "5c739b14f16af3c2b4cdfe1eeda9ddee1fd57770",
    "f27b1dd4a215a987c9fe71ab1ed371d233d618b4",
    "f94fd536cfd8ecb3832919518f36ac22806099e2",
    "1609.02748v2",
    "2409.17711v1",
]


def load_baseline():
    papers_raw = json.loads(PAPERS_FILE.read_text(encoding="utf-8"))
    papers_by_id = {p["id"]: p for p in papers_raw}

    units_raw = json.loads(UNITS_FILE.read_text(encoding="utf-8"))
    units_by_id = {u["paper_id"]: u for u in units_raw}

    return papers_by_id, units_by_id


def run_dry_run():
    papers_by_id, units_by_id = load_baseline()
    print("=" * 80)
    print("DRY-RUN: Inspecting Target Cases for Verification")
    print("=" * 80)

    print("\n--- [P0c Units v6 Target Cases] ---")
    for pid in TARGET_P0C_PAPERS:
        p = papers_by_id[pid]
        old_u = units_by_id[pid]
        print(f"\n* Paper {pid}: {p['title'][:70]}...")
        sentences = split_abstract_into_sentences(p["abstract"])
        for s in sentences:
            if (pid == "1703.03078v3" and s.sentence_id == 2) or (pid == "2110.08122v3" and s.sentence_id == 6):
                print(f"  Sentence {s.sentence_id} (Target): {s.text}")
                old_matching = [u["text"] for u in old_u["units"] if u["sentence_id"] == s.sentence_id]
                print(f"  Old Units (v5): {old_matching}")

    print("\n--- [P2 Mentions v8 Target Cases] ---")
    for pid in TARGET_P2_PAPERS:
        p = papers_by_id[pid]
        old_u = units_by_id[pid]
        print(f"\n* Paper {pid}: {p['title'][:70]}...")
        for u in old_u["units"]:
            sid = u["sentence_id"]
            # Highlight known trouble units
            is_target = False
            if pid == "1609.02748v2" and sid == 3:
                is_target = True
            elif pid == "2409.17711v1" and sid == 3:
                is_target = True
            elif pid == "2204.08326v1" and sid in (5, 7):
                is_target = True
            elif pid == "6eb5f6ecf19879ac2a78d2b3367e0881f2708417" and sid == 1:
                is_target = True
            elif pid == "e0056a731c5170202e62d77d9d27853f0a4b8725" and sid in (2, 5):
                is_target = True
            elif pid == "5c739b14f16af3c2b4cdfe1eeda9ddee1fd57770" and sid in (1, 2, 3):
                is_target = True
            elif pid == "f27b1dd4a215a987c9fe71ab1ed371d233d618b4" and sid == 4:
                is_target = True
            elif pid == "f94fd536cfd8ecb3832919518f36ac22806099e2" and sid in (2, 3):
                is_target = True

            if is_target:
                ms = [f"{m['text']} [{m['entity_type']}]" for m in u["mentions"]]
                print(f"  Unit S{sid}.{u['unit_id']}: {u['text']}")
                print(f"    Old Mentions (v7): {ms or 'NONE (EMPTY)'}")

    print("\n" + "=" * 80)
    print("Dry-run complete. All target papers and baseline units located successfully.")
    print("=" * 80)


def run_verification():
    settings = get_settings()
    papers_by_id, units_by_id = load_baseline()

    results = {
        "p0c_version": UNITS_PROMPT_VERSION,
        "mentions_version": MENTIONS_PROMPT_VERSION,
        "p0c_cases": [],
        "p2_cases": [],
    }

    print("=" * 80)
    print(f"LIVE VERIFICATION: Running P0c ({UNITS_PROMPT_VERSION}) & P2 ({MENTIONS_PROMPT_VERSION})")
    print("=" * 80)

    # 1. Verify P0c cases
    print("\n>>> Phase 1: Verifying P0c Units (Prompt v6)...")
    for pid in TARGET_P0C_PAPERS:
        paper_dict = papers_by_id[pid]
        print(f"  Decomposing paper {pid}...")
        u_res = decompose_abstract(pid, paper_dict["abstract"], settings)
        old_paper_units = units_by_id[pid]["units"]

        target_sid = 2 if pid == "1703.03078v3" else 6
        old_units = [u["text"] for u in old_paper_units if u["sentence_id"] == target_sid]
        new_units = [u.text for u in u_res.units if u.sentence_id == target_sid]

        case_record = {
            "paper_id": pid,
            "target_sentence_id": target_sid,
            "old_units": old_units,
            "new_units": new_units,
        }
        results["p0c_cases"].append(case_record)
        print(f"    Target Sentence {target_sid}:")
        print(f"      OLD (v5): {old_units}")
        print(f"      NEW (v6): {new_units}")

    # 2. Verify P2 Mentions cases
    print("\n>>> Phase 2: Verifying P2 Mentions (Prompt v8)...")
    for pid in TARGET_P2_PAPERS:
        old_paper_data = units_by_id[pid]
        original_units = [SentenceUnit(**u) for u in old_paper_data["units"]]
        print(f"  Extracting mentions for paper {pid} ({len(original_units)} units)...")
        m_res = extract_mentions(pid, original_units, settings)

        new_by_id = {u.unit_id: [f"{m.text} [{m.entity_type}]" for m in u.mentions] for u in m_res.units}
        old_by_id = {u["unit_id"]: [f"{m['text']} [{m['entity_type']}]" for m in u.get("mentions", [])] for u in old_paper_data["units"]}

        # Compare target units for this paper
        for u in original_units:
            sid = u.sentence_id
            uid = u.unit_id
            is_target = False
            case_type = ""

            if pid == "1609.02748v2" and sid == 3:
                is_target, case_type = True, "Subject Neglect (aspect extraction)"
            elif pid == "2409.17711v1" and sid == 3:
                is_target, case_type = True, "Subject Neglect (Pointwise methods)"
            elif pid == "2204.08326v1" and sid in (5, 7):
                is_target, case_type = True, "Subject Neglect (MP2) / Decay (momentum update, annotation bias)"
            elif pid == "6eb5f6ecf19879ac2a78d2b3367e0881f2708417" and sid == 1:
                is_target, case_type = True, "Multi-Unit Decay (automated source-code summarization)"
            elif pid == "e0056a731c5170202e62d77d9d27853f0a4b8725" and sid in (2, 5):
                is_target, case_type = True, "Multi-Unit Decay (semantic segmentation across metrics)"
            elif pid == "5c739b14f16af3c2b4cdfe1eeda9ddee1fd57770" and sid in (1, 2, 3):
                is_target, case_type = True, "Broad Concept Blindspot (Deep neural networks, AI)"
            elif pid == "f27b1dd4a215a987c9fe71ab1ed371d233d618b4" and sid == 4:
                is_target, case_type = True, "Broad Concept Blindspot (neural networks)"
            elif pid == "f94fd536cfd8ecb3832919518f36ac22806099e2" and sid in (2, 3):
                is_target, case_type = True, "Boundary Inflation (Task) / Blindspot (sentiment analysis)"

            if is_target:
                old_m = old_by_id.get(uid, [])
                new_m = new_by_id.get(uid, [])
                case_item = {
                    "paper_id": pid,
                    "unit_id": uid,
                    "sentence_id": sid,
                    "unit_text": u.text,
                    "case_type": case_type,
                    "old_mentions": old_m,
                    "new_mentions": new_m,
                }
                results["p2_cases"].append(case_item)

    # Save results
    RESULTS_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved detailed results to {RESULTS_FILE}")

    # Print Summary Table
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY: BEFORE (v7) vs AFTER (v8)")
    print("=" * 80)
    for c in results["p2_cases"]:
        print(f"\n[Case: {c['case_type']}]")
        print(f"Paper: {c['paper_id']} | Unit {c['unit_id']}: \"{c['unit_text'][:80]}...\"")
        print(f"  - BEFORE (v7): {c['old_mentions'] or 'NONE'}")
        print(f"  - AFTER  (v8): {c['new_mentions'] or 'NONE'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Inspect target cases without calling APIs")
    parser.add_argument("--run", action="store_true", help="Execute live LLM calls and generate verification report")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
    elif args.run:
        run_verification()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
