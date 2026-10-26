"""Read the P7 coverage grid on real abstracts: P0c units -> P1 roles -> P2 mentions -> P3 concepts -> grid.

Uses the cached paper sets in phase2/run_cache/ and the per-step caches, so a repeat run is cheap; a first run
makes real LLM calls. Prints the grid, the stats and every gap with the member mention texts for hand reading.

    cd backend && python scripts/p7_grid_smoke.py Q01 Q02 --limit 10
    cd backend && python scripts/p7_grid_smoke.py Q01 Q02 Q03 --limit 20 --refresh   # fetch 20 papers once (real search)

The block size of the P3 calls comes from CONCEPTS_BLOCK_SIZE (0 = one call per type); set it in the environment to
compare configurations. The P3 counters (blocks, missing ids, singletons, calls, prompt characters) are printed.
"""

from __future__ import annotations

import argparse
import asyncio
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

DATA_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data"
CACHE_DIR = DATA_DIR / "phase2" / "run_cache"


def load_papers(question_id: str, limit: int, refresh: bool) -> tuple[str, list[dict]]:
    """Cached paper set of one benchmark question; with `refresh`, search again when it holds fewer than `limit`."""
    path = CACHE_DIR / f"{question_id}.json"
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if len(cached.get("papers", [])) >= limit or not refresh:
        return cached["question"], cached["papers"][:limit]

    from app.embeddings import EmbeddingService
    from app.llm import dspy_context
    from app.services.search import SearchAgent

    settings = get_settings()
    questions = json.loads((DATA_DIR / "benchmark_questions.json").read_text(encoding="utf-8"))
    question = next(q["question"] for q in questions if q["id"] == question_id)
    agent = SearchAgent(settings.semantic_scholar_api_key, settings=settings, embedder=EmbeddingService(settings))

    async def search():
        with dspy_context(settings):
            return await agent.run(question, limit=limit)

    papers = [paper.model_dump() for paper in asyncio.run(search()).papers]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"question": question, "papers": papers}, ensure_ascii=False, indent=1), encoding="utf-8")
    return question, papers


def run_question(question_id: str, limit: int, gap_limit: int, refresh: bool) -> None:
    settings = get_settings()
    question, papers = load_papers(question_id, limit, refresh)
    print(f"\n=== {question_id}: {question} ({len(papers)} papers) ===")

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
    for kind in ("method", "task"):
        c = graph.diagnostics.get(kind, {})
        print(
            f"P3 {kind}: mentions={c.get('mentions')} blocks={c.get('blocks')} calls={c.get('calls')} "
            f"missing_first_pass={c.get('missing_first_pass')} missing_after_reask={c.get('missing_after_reask')} "
            f"blocks_failed={c.get('blocks_failed')} prompt_chars={c.get('prompt_chars')}"
        )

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
    parser.add_argument("--limit", type=int, default=10, help="papers per question")
    parser.add_argument("--refresh", action="store_true", help="search again when the cached set has fewer papers than --limit")
    parser.add_argument("--gaps", type=int, default=20, help="gaps to print (the pipeline cuts at COVERAGE_GAP_LIMIT)")
    args = parser.parse_args()
    for question_id in args.questions:
        run_question(question_id, args.limit, args.gaps, args.refresh)


if __name__ == "__main__":
    main()
