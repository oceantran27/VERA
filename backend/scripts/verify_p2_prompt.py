"""Verification script for the P2 mention prompt (the version printed at run time) on real benchmark papers.
Runs 2 passes (Run 1 and Run 2) over 3 historical benchmark papers:
- Q01: NER paper (31be4406...)
- Q12: Webpage segmentation paper (8269d397...)
- Q20: Rice leaf disease detection paper (a6be472c...)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.llm import complete_text
from app.services.sentence_mentions import extract_mentions, MENTIONS_PROMPT_VERSION
from app.services.sentence_units import decompose_abstract

DATA_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "phase2" / "run_cache"


def load_target_papers():
    # 1. Q01
    q01 = json.loads((DATA_DIR / "Q01.json").read_text(encoding="utf-8"))
    paper_q01 = q01["papers"][0]  # 31be4406...

    # 2. Q12
    q12 = json.loads((DATA_DIR / "Q12.json").read_text(encoding="utf-8"))
    paper_q12 = next(p for p in q12["papers"] if p["id"] == "8269d397d83617c2620e9ad53f9cdabbcdd302bf")

    # 3. Q20
    q20 = json.loads((DATA_DIR / "Q20.json").read_text(encoding="utf-8"))
    paper_q20 = next(p for p in q20["papers"] if p["id"] == "a6be472cfd0f2a50ca4de2c19aaac79434f09a0d")

    return [
        ("Q01_NER", paper_q01),
        ("Q12_WebpageSegmentation", paper_q12),
        ("Q20_RiceDisease", paper_q20),
    ]


def run_experiment():
    settings = get_settings()
    model = settings.mentions_model or settings.llm_model
    call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

    papers = load_target_papers()

    print("================================================================================")
    print(f"VERIFYING P2 PROMPT ({MENTIONS_PROMPT_VERSION}) ON REAL PAPERS WITH {model}")
    print("================================================================================")

    # Pre-decompose units so both runs operate on the exact same units
    paper_units = {}
    for key, paper in papers:
        res = decompose_abstract(paper["id"], paper["abstract"], settings)
        paper_units[key] = res.units
        print(f"[{key}] Decomposed into {len(res.units)} sentence units.")

    # Storage for run 1 and run 2
    runs_data = {1: {}, 2: {}}

    for run_id in (1, 2):
        print(f"\n>>> EXECUTING RUN {run_id} (temp = 0.0)...")
        for key, paper in papers:
            units = paper_units[key]
            captured_raw = []

            def intercept_llm(prompt: str) -> str:
                ans = complete_text(call_settings, prompt)
                captured_raw.append(ans)
                return ans

            result = extract_mentions(paper["id"], units, settings, llm=intercept_llm)
            raw = captured_raw[0] if captured_raw else ""

            # Check verbatim
            verbatim_errors = []
            for u in result.units:
                for m in u.mentions:
                    span_text = u.text[m.span[0] : m.span[1]]
                    if span_text != m.text:
                        verbatim_errors.append((u.unit_id, m.text, span_text))

            runs_data[run_id][key] = {
                "raw": raw,
                "result": result,
                "verbatim_errors": verbatim_errors,
            }

    print("\n================================================================================")
    print("ANALYSIS OF RESULTS")
    print("================================================================================")

    bare_nouns = {"word", "dataset", "image", "model", "metrics", "approach", "system"}
    bare_verbs_adj = {"fine-tuned", "evaluated", "deep", "neural"}

    for key, paper in papers:
        print(f"\n### Target: {key} ({paper['title']})")
        r1 = runs_data[1][key]
        r2 = runs_data[2][key]

        raw1, res1 = r1["raw"], r1["result"]
        raw2, res2 = r2["raw"], r2["result"]

        # 1. Output Format & Planning block
        has_planning_1 = "<planning>" in raw1.lower()
        has_planning_2 = "<planning>" in raw2.lower()
        is_list_json_1 = raw1.strip().startswith("[") and raw1.strip().endswith("]")
        is_list_json_2 = raw2.strip().startswith("[") and raw2.strip().endswith("]")

        print(f"  [Crit 1 - Direct JSON List Output]:")
        print(f"    Run 1: Direct List JSON = {is_list_json_1}, Contains <planning> = {has_planning_1}, Len = {len(raw1)} chars")
        print(f"    Run 2: Direct List JSON = {is_list_json_2}, Contains <planning> = {has_planning_2}, Len = {len(raw2)} chars")

        # 2. Mention counts and types
        m1 = [(u.unit_id, m.text, m.entity_type) for u in res1.units for m in u.mentions]
        m2 = [(u.unit_id, m.text, m.entity_type) for u in res2.units for m in u.mentions]

        print(f"  [Crit 2 & 5 - Counts & Stability]:")
        print(f"    Run 1 mention count: {len(m1)} (diagnostics: {res1.diagnostics['mentions_per_type']}, dropped_rate: {res1.diagnostics['dropped_rate']})")
        print(f"    Run 2 mention count: {len(m2)} (diagnostics: {res2.diagnostics['mentions_per_type']}, dropped_rate: {res2.diagnostics['dropped_rate']})")

        set1 = set((m[1].lower(), m[2]) for m in m1)
        set2 = set((m[1].lower(), m[2]) for m in m2)
        intersection = set1 & set2
        union = set1 | set2
        jaccard = len(intersection) / len(union) if union else 1.0
        print(f"    Unique (term, type) - Run 1: {len(set1)}, Run 2: {len(set2)}")
        print(f"    Jaccard Similarity (unique term+type): {jaccard:.3f}")
        if set1 - set2:
            print(f"    Terms in Run 1 only: {sorted(set1 - set2)}")
        if set2 - set1:
            print(f"    Terms in Run 2 only: {sorted(set2 - set1)}")

        # 3. Verbatim & Unplaced
        print(f"  [Crit 4 - Verbatim Substring & Unplaced]:")
        print(f"    Run 1 verbatim errors: {len(r1['verbatim_errors'])}, unplaced: {res1.diagnostics['unplaced']}")
        print(f"    Run 2 verbatim errors: {len(r2['verbatim_errors'])}, unplaced: {res2.diagnostics['unplaced']}")
        if res1.diagnostics["unplaced_terms"]:
            print(f"    Run 1 unplaced terms: {res1.diagnostics['unplaced_terms']}")
        if res2.diagnostics["unplaced_terms"]:
            print(f"    Run 2 unplaced terms: {res2.diagnostics['unplaced_terms']}")

        # 4. Bare nouns and weak spans
        bare_found_1 = [m[1] for m in m1 if m[1].lower().strip() in bare_nouns or m[1].lower().strip() in bare_verbs_adj]
        bare_found_2 = [m[1] for m in m2 if m[1].lower().strip() in bare_nouns or m[1].lower().strip() in bare_verbs_adj]
        print(f"  [Crit 3 - Bare / Weak Spans]:")
        print(f"    Run 1 bare/weak: {bare_found_1}")
        print(f"    Run 2 bare/weak: {bare_found_2}")

        # 5. Domain specific checks
        print(f"  [Domain & Historical Checks]:")
        all_terms_types_1 = {m[1].lower(): m[2] for m in m1}
        all_terms_types_2 = {m[1].lower(): m[2] for m in m2}

        # Check models as method
        model_checks = ["bert", "bilstm-crf", "roberta", "densenet-169", "resnet50", "unet", "fcn-8", "segnet"]
        for mc in model_checks:
            for tt, name in [(all_terms_types_1, "Run 1"), (all_terms_types_2, "Run 2")]:
                matches = [k for k in tt if mc in k]
                for match in matches:
                    print(f"    [{name}] Model check '{match}': {tt[match]} (Expected: Method)")

        # Check specific Q12 terms
        if key == "Q12_WebpageSegmentation":
            for tt, name in [(all_terms_types_1, "Run 1"), (all_terms_types_2, "Run 2")]:
                found_seg = any("semantic segmentation of webpages" in k for k in tt)
                found_dl = any("deep learning methods for classifying webpages" in k or "deep learning methods" in k for k in tt)
                found_app = any("semantic segmentation approach" in k or "seg-unet" in k for k in tt)
                print(f"    [{name}] Q12 'semantic segmentation of webpages': {found_seg}")
                print(f"    [{name}] Q12 'deep learning methods...': {found_dl}")
                print(f"    [{name}] Q12 'semantic segmentation approach / Seg-UNet': {found_app}")

        # Check Q20 newline term
        if key == "Q20_RiceDisease":
            for tt, name in [(all_terms_types_1, "Run 1"), (all_terms_types_2, "Run 2")]:
                found_rice = any("rice leaf disease detection" in k for k in tt)
                print(f"    [{name}] Q20 'rice leaf disease detection' captured: {found_rice}")


if __name__ == "__main__":
    run_experiment()
