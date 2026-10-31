"""Live verification script for P3 concept graph prompt v4 on real P2 data.
Tests 3 live cases on real benchmark papers:
- Case 1: Q01 (NER / Information Extraction) - 3 papers
- Case 2: Q12 (Webpage / Document Segmentation) - 3 papers
- Case 3: Q20 (Image Recognition / Agriculture Disease Detection) - 3 papers
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.llm import complete_text
from app.services.concept_graph import (
    CONCEPTS_PROMPT_VERSION,
    build_concept_graph,
    _extract_json_text,
    _Marked,
    _mark,
)
from app.services.sentence_mentions import extract_mentions
from app.services.sentence_units import decompose_abstract

CACHE_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "phase2" / "run_cache"


def load_case_papers(qid: str, limit: int = 3) -> tuple[str, list[dict]]:
    path = CACHE_DIR / f"{qid}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["question"], data["papers"][:limit]


def run_live_verification():
    settings = get_settings()
    model = settings.concepts_model or settings.llm_model
    call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

    cases = [
        ("Case 1 - Q01: NER", "Q01", 3),
        ("Case 2 - Q12: Webpage Segmentation", "Q12", 3),
        ("Case 3 - Q20: Disease Detection", "Q20", 3),
    ]

    print("=" * 80)
    print(f"LIVE VERIFICATION OF P3 PROMPT ({CONCEPTS_PROMPT_VERSION}) ON REAL P2 DATA")
    print(f"Target Model: {model} (temp = 0.0)")
    print("=" * 80)

    summary_reports = []

    for label, qid, limit in cases:
        question, papers = load_case_papers(qid, limit)
        print(f"\n>>> Running {label}: {question} ({len(papers)} papers)")

        # 1. Prepare P2 units & mentions
        t0_prep = time.time()
        units_by_paper = {}
        for p in papers:
            units = decompose_abstract(p["id"], p["abstract"], settings).units
            mentions_res = extract_mentions(p["id"], units, settings)
            units_by_paper[p["id"]] = mentions_res.units
        prep_time = time.time() - t0_prep
        print(f"    [P2 Prep] Finished in {prep_time:.2f}s")

        # 2. Intercept LLM calls in P3 to inspect raw prompt & response
        intercepted = []

        def live_llm(prompt: str) -> str:
            t0 = time.time()
            ans = complete_text(call_settings, prompt)
            duration = time.time() - t0
            intercepted.append({"prompt": prompt, "raw_response": ans, "duration": duration})
            return ans

        t0_p3 = time.time()
        # Ensure fresh run without cache by setting concepts_cache_path=None
        live_settings = settings.model_copy(update={"concepts_cache_path": None})
        result = build_concept_graph(units_by_paper, live_settings, llm=live_llm)
        p3_time = time.time() - t0_p3

        print(f"    [P3 Run] Finished in {p3_time:.2f}s, LLM calls made: {len(intercepted)}")

        # 3. Analyze raw outputs and concept graph structure
        case_report = {
            "case": label,
            "question": question,
            "paper_count": len(papers),
            "p3_time": round(p3_time, 2),
            "graph_dropped": result.graph_dropped,
            "warnings": result.warnings,
            "diagnostics": result.diagnostics,
            "calls": len(intercepted),
            "call_details": [],
            "concepts_summary": [],
        }

        for idx, call in enumerate(intercepted, 1):
            raw = call["raw_response"]
            is_array_first = "[" in raw and ("{" not in raw or raw.find("[") < raw.find("{"))
            has_analysis = "Analysis:" in raw or "Step 1" in raw
            
            # Extract JSON substring after JSON:
            json_part = _extract_json_text(raw)
            start_bracket = json_part.find("[")
            end_bracket = json_part.rfind("]")
            raw_json = json_part[start_bracket : end_bracket + 1] if start_bracket != -1 and end_bracket != -1 else ""

            parsed_type = "unknown"
            try:
                parsed_val = json.loads(raw_json)
                parsed_type = "direct_json_list" if isinstance(parsed_val, list) else "json_object"
            except Exception:
                parsed_type = "invalid_json"

            case_report["call_details"].append({
                "call_id": idx,
                "duration": round(call["duration"], 2),
                "has_analysis": has_analysis,
                "is_direct_array": parsed_type == "direct_json_list",
                "raw_preview": raw[:250].replace("\n", " ") + "...",
            })

        for c in result.concepts:
            case_report["concepts_summary"].append({
                "id": c.concept_id,
                "name": c.member_mentions[0].text if c.member_mentions else "empty",
                "mentions": len(c.member_mentions),
                "parents": c.parent_concept_ids,
            })

        summary_reports.append(case_report)

    # Output full structured analysis
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY & AUDIT REPORT")
    print("=" * 80)
    print(json.dumps(summary_reports, indent=2, ensure_ascii=False))

    # Save to disk for inspection
    out_file = Path(__file__).resolve().parent / "p3_live_results.json"
    out_file.write_text(json.dumps(summary_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {out_file}")


if __name__ == "__main__":
    run_live_verification()
