"""Read the P7 coverage grid on real abstracts: P0c units -> P1 roles -> P2 mentions -> P3 concepts -> grid.

Uses the cached paper sets in phase2/run_cache/ and the per-step caches, so a repeat run is cheap; a first run
makes real LLM calls. Prints the grid, the stats and every gap with the member mention texts for hand reading.

    cd backend && python scripts/p7_grid_smoke.py Q01 Q02 --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.services.concept_graph import build_concept_graph  # noqa: E402
from app.services.hierarchy_resolution import build_coverage_grid  # noqa: E402
from app.services.sentence_mentions import extract_mentions  # noqa: E402
from app.services.sentence_roles import assign_roles  # noqa: E402
from app.services.sentence_units import decompose_abstract  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "phase2" / "run_cache"


def run_question(question_id: str, limit: int, gap_limit: int) -> None:
    settings = get_settings()
    data = json.loads((CACHE_DIR / f"{question_id}.json").read_text(encoding="utf-8"))
    papers = data["papers"][:limit]
    print(f"\n=== {question_id}: {data['question']} ({len(papers)} papers) ===")

    units_by_paper = {}
    for paper in papers:
        units = decompose_abstract(paper["id"], paper["abstract"], settings).units
        units = assign_roles(paper["id"], units, settings).units
        units_by_paper[paper["id"]] = extract_mentions(paper["id"], units, settings).units

    graph = build_concept_graph(units_by_paper, settings)
    for warning in graph.warnings:
        print("WARNING:", warning)
    if graph.graph_dropped:
        print("Concept graph dropped; no grid.")
        return
    print("P3 diagnostics:", json.dumps(graph.diagnostics, ensure_ascii=False))

    gaps, stats = build_coverage_grid(graph.units, graph.concepts, gap_limit)
    print("Grid stats:", stats.as_dict())
    by_id = {concept.concept_id: concept for concept in graph.concepts}
    for gap in gaps:
        method, task = by_id[gap.method_concept_id], by_id[gap.task_concept_id]
        print(f"- GAP {gap.method_name!r} x {gap.task_name!r} (support {gap.support})")
        print(f"    method mentions: {sorted({m.text for m in method.member_mentions})}")
        print(f"    task mentions:   {sorted({m.text for m in task.member_mentions})}")
        print(f"    other tasks: {list(gap.other_tasks)}; other methods: {list(gap.other_methods)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="+", help="question ids such as Q01")
    parser.add_argument("--limit", type=int, default=10, help="papers per question (cached sets hold 10)")
    parser.add_argument("--gaps", type=int, default=20, help="gaps to print (the pipeline cuts at COVERAGE_GAP_LIMIT)")
    args = parser.parse_args()
    for question_id in args.questions:
        run_question(question_id, args.limit, args.gaps)


if __name__ == "__main__":
    main()
