"""Phase 2a: build the candidate-pair pool for the P3 (concept hierarchy) goldset.

For each benchmark question: SearchAgent -> ExtractionAgent (encoders, no LLM) -> P1
provenance check -> keep Method/Task/Metric mentions -> the same Steps 1-3 that
`ConceptAlignmentAgent` runs in the pipeline (group, singleton definitions, cosine
blocking). Only the singleton-definition step calls an LLM (1 call per question).

Papers/claims are cached per question so reruns do not hit the search APIs again.
Research tooling only; not part of the request path.

Usage (from backend/):
    python scripts/phase2_build_pool.py                # all questions
    python scripts/phase2_build_pool.py --only Q01 Q07 # subset
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy  # noqa: F401,E402  # Must precede dspy import to avoid its lazy_import circular dependency

from app.config import get_settings  # noqa: E402
from app.embeddings import EmbeddingService  # noqa: E402
from app.llm import dspy_context  # noqa: E402
from app.models import Claim, Paper  # noqa: E402
from app.services.pipeline import ConceptAlignmentAgent, ExtractionAgent  # noqa: E402
from app.services.search import SearchAgent  # noqa: E402

P3_ENTITY_TYPES = ("Task", "Method", "Metric")
POOL_THRESHOLD = 0.75
DATA_DIR = Path("app/evaluation/data")
PHASE2_DIR = DATA_DIR / "phase2"
CACHE_DIR = PHASE2_DIR / "run_cache"
QUESTIONS_PATH = DATA_DIR / "benchmark_questions.json"
# Bump when P2 extraction changes: stale caches are re-extracted from their cached papers (no new search).
# v2 = huyakaz SciERC checkpoint (pinned) + span cleaning (whole-abstract input); v3 = per-sentence input with +-1 sentence context.
EXTRACTION_VERSION = "p2-v3-huyakaz-cleaned-sentence-win1"


def check_p1_provenance(papers: dict[str, Paper], claims: list[Claim]) -> None:
    """P1 invariant: claim.text in abstract and abstract[start:end] == mention.text."""
    for claim in claims:
        abstract = papers[claim.paper_id].abstract
        if claim.text not in abstract:
            raise AssertionError(f"P1 violated: claim not in abstract ({claim.paper_id}): {claim.text!r}")
        for mention in claim.entities:
            start, end = mention.span
            if abstract[start:end] != mention.text:
                raise AssertionError(
                    f"P1 violated: span mismatch ({claim.paper_id}): {abstract[start:end]!r} != {mention.text!r}"
                )
            if mention.text not in claim.text:
                raise AssertionError(f"mention not inside its claim ({claim.paper_id}): {mention.text!r}")


async def load_or_extract(qid: str, question: str, search: SearchAgent, extractor: ExtractionAgent):
    cache_path = CACHE_DIR / f"{qid}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        papers = [Paper.model_validate(p) for p in cached["papers"]]
        if cached.get("extraction_version") == EXTRACTION_VERSION:
            return papers, [Claim.model_validate(c) for c in cached["claims"]]
    else:
        results = await search.run(question, limit=10)
        papers = results.papers

    claims: list[Claim] = []
    for paper in papers:
        claims.extend(extractor.forward(question, paper))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "question": question,
                "extraction_version": EXTRACTION_VERSION,
                "papers": [p.model_dump() for p in papers],
                "claims": [c.model_dump(mode="json") for c in claims],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return papers, claims


def restrict_entity_types(claims: list[Claim]) -> list[Claim]:
    kept: list[Claim] = []
    for claim in claims:
        entities = [m for m in claim.entities if m.entity_type in P3_ENTITY_TYPES]
        kept.append(claim.model_copy(update={"entities": entities}))
    return kept


async def build_pool(qid: str, question: str, search, extractor, agent, settings) -> dict:
    papers, claims = await load_or_extract(qid, question, search, extractor)
    paper_by_id = {p.id: p for p in papers}
    check_p1_provenance(paper_by_id, claims)

    claims = restrict_entity_types(claims)
    groups, contexts = agent._group_mentions(claims)
    keys = list(groups.keys())

    with dspy_context(settings):
        definitions = agent._define_singletons(keys, contexts)
    # Pool is kept at the wider 0.75 so the 0.75-0.85 band can be audited; the P3 threshold
    # (0.85) is applied downstream from the stored `similarity`.
    candidates = await agent._candidate_pairs(keys, definitions, threshold=POOL_THRESHOLD)

    def mention_record(key):
        text, context_claim = contexts[key]
        claim_index, _ = groups[key][0]
        first_claim = claims[claim_index]
        paper_ids = sorted({claims[ci].paper_id for ci, _ in groups[key]})
        # Mandatory filter (DEC-MODEL-06): the mention must sit verbatim in its own context.
        if text.lower() not in context_claim.lower():
            return None
        return {
            "text": text,
            "entity_type": key[0],
            "context_claim": context_claim,
            "paper_id": first_claim.paper_id,
            "paper_title": paper_by_id[first_claim.paper_id].title,
            "paper_ids": paper_ids,
            "definition": definitions[key],
        }

    pairs = []
    for key_a, key_b, similarity in candidates:
        rec_a, rec_b = mention_record(key_a), mention_record(key_b)
        if rec_a is None or rec_b is None:
            continue
        pairs.append(
            {
                "pair_id": f"{qid}-P{len(pairs) + 1:03d}",
                "run_id": qid,
                "similarity": round(similarity, 4),
                "mention_a": rec_a,
                "mention_b": rec_b,
            }
        )

    mentions = [r for r in (mention_record(k) for k in keys) if r is not None]
    pool = {
        "run_id": qid,
        "question": question,
        "n_papers": len(papers),
        "n_mentions": len(mentions),
        "mentions": mentions,
        "pairs": pairs,
    }
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    (PHASE2_DIR / f"pool_{qid}.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    return pool


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="question ids to process, e.g. Q01 Q07")
    args = parser.parse_args()

    settings = get_settings()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]

    embedder = EmbeddingService(settings)
    search = SearchAgent(settings.semantic_scholar_api_key, settings=settings, embedder=embedder)
    extractor = ExtractionAgent()
    agent = ConceptAlignmentAgent(embedder=embedder)

    rows = []
    for q in questions:
        try:
            pool = await build_pool(q["id"], q["question"], search, extractor, agent, settings)
        except Exception as exc:  # per-question fault isolation: report and continue
            print(f"{q['id']} FAILED: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            continue
        by_type = {t: sum(1 for p in pool["pairs"] if p["mention_a"]["entity_type"] == t) for t in P3_ENTITY_TYPES}
        rows.append((q["id"], q["topic"], pool["n_papers"], pool["n_mentions"], len(pool["pairs"]), by_type))
        print(
            f"{q['id']} {q['topic'][:32]:32} papers={pool['n_papers']} mentions={pool['n_mentions']} "
            f"pairs={len(pool['pairs'])} {by_type}",
            flush=True,
        )
        await asyncio.sleep(1)

    print("\nTotal pairs:", sum(r[4] for r in rows), "| questions:", len(rows))
    print("Smallest by pair count:", sorted(((r[4], r[0], r[1]) for r in rows))[:6])


if __name__ == "__main__":
    asyncio.run(main())
