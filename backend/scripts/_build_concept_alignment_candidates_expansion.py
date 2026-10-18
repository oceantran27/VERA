"""Throwaway helper for Phase 1 of
`.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md` (train/val/test
expansion pool for GEPA/MIPROv2 optimization of `BatchSingletonDefinitionSignature`
+ `RelationalDefinitionSignature`).

Sibling of `_build_concept_alignment_candidates.py` (OI-5 gold set prep) -- same
Steps 1-3 regeneration logic (exact-match grouping -> batched singleton definitions
-> embedding-cosine candidate filter), but pointed at the 18/24 2026-09-14 runs that
script did NOT use (that script used every 4th of 24 runs, 6 total). This script
explicitly EXCLUDES those 6 runs -- verified by assertion below -- so the resulting
pool has zero run/paper overlap with the existing 30-pair OI-5 gold set
(`concept_alignment_gold_pairs.json`) and its parent pool
(`concept_alignment_candidate_pool.json`).

Unlike the original script, the singleton-definer call is CHUNKED
(SINGLETON_CHUNK_SIZE items/call) instead of 1 call for all groups: 18 runs yields
~3x the unique-mention groups of the original 6-run pool (which was already ~447
groups), and a single unbounded batch risks truncated/invalid JSON output at that
scale. Chunking changes nothing about the definitions themselves (each item's
definition is still generated independently within a chunk, matching production
`BatchSingletonDefinitionSignature` semantics), only how many groups share one
LLM call.

Not part of the evaluation framework; run once, output feeds manual curation
(Phase 1 of the plan above), never wired into `ConceptAlignmentAgent`.
"""

from __future__ import annotations

import asyncio
import glob
import json
import re
from pathlib import Path

import numpy  # noqa: F401  # Must precede dspy import to avoid its lazy_import circular dependency
import dspy

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.llm import dspy_context, parse_json_payload
from app.services.pipeline import (
    _CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD,
    BatchSingletonDefinitionSignature,
    BatchSingletonSchema,
    _cosine_similarity,
    _mention_key,
)

PAPER_HEADER_RE = re.compile(r"#### Paper \[\d+/\d+\]: (.+?) \(ID: `([^`]+)`\)")
CLAIMS_BLOCK_RE = re.compile(r"- \*\*Extracted Claims \(\d+\)\*\*:\n```json\n(.*?)\n```", re.S)

RUN_GLOB = "logs/pipeline_runs/run_20260914_*.md"

# Must match exactly the 6 runs `_build_concept_alignment_candidates.py` selected
# (`sorted(glob(...))[::4][:6]`) -- excluded here so this pool has zero overlap
# with the existing 30-pair gold set / its parent pool. Verified by assertion in
# main(), not just this hardcoded list -- if the log directory changes, the
# assertion catches drift instead of silently reusing "old" runs.
EXCLUDED_RUNS = {
    "run_20260914_062738_e3577dc4",
    "run_20260914_064329_8b166643",
    "run_20260914_070053_b19b2421",
    "run_20260914_071121_f6d8f40b",
    "run_20260914_072409_6c54ee59",
    "run_20260914_073740_a8810b5c",
}

SINGLETON_CHUNK_SIZE = 300
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_candidate_pool_expansion.json")


def load_claims_from_logs(log_paths: list[str]) -> list[dict]:
    all_claims: list[dict] = []
    for path in log_paths:
        text = Path(path).read_text(encoding="utf-8")
        run_id = Path(path).stem
        paper_matches = list(PAPER_HEADER_RE.finditer(text))
        for i, pm in enumerate(paper_matches):
            title = pm.group(1)
            start = pm.end()
            end = paper_matches[i + 1].start() if i + 1 < len(paper_matches) else len(text)
            segment = text[start:end]
            cm = CLAIMS_BLOCK_RE.search(segment)
            if not cm:
                continue
            try:
                claims = json.loads(cm.group(1))
            except json.JSONDecodeError:
                continue
            for claim in claims:
                claim["paper_title"] = title
                claim["source_run"] = run_id
                all_claims.append(claim)
    return all_claims


def group_exact_match(all_claims: list[dict]) -> tuple[dict, dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    contexts: dict[tuple[str, str], dict] = {}
    for claim in all_claims:
        for mention in claim.get("entities", []):
            key = _mention_key(mention["entity_type"], mention["text"])
            groups.setdefault(key, []).append(mention)
            contexts.setdefault(
                key,
                {
                    "text": mention["text"],
                    "entity_type": mention["entity_type"],
                    "context_claim": claim["text"],
                    "paper_id": claim["paper_id"],
                    "paper_title": claim.get("paper_title", ""),
                    "source_run": claim.get("source_run", ""),
                },
            )
    return groups, contexts


def define_singletons_chunked(keys: list[tuple[str, str]], contexts: dict, settings) -> dict[tuple[str, str], str]:
    """Batched singleton definitions, chunked at SINGLETON_CHUNK_SIZE items/call --
    see module docstring for why chunking is needed at this 18-run scale."""
    definer = dspy.Predict(BatchSingletonDefinitionSignature)
    definitions: dict[tuple[str, str], str] = {}
    with dspy_context(settings):
        for start in range(0, len(keys), SINGLETON_CHUNK_SIZE):
            chunk_keys = keys[start : start + SINGLETON_CHUNK_SIZE]
            items = [
                {
                    "id": i,
                    "entity_text": contexts[key]["text"],
                    "entity_type": key[0],
                    "context_claim": contexts[key]["context_claim"],
                }
                for i, key in enumerate(chunk_keys)
            ]
            items_json = json.dumps(items, ensure_ascii=False)
            prediction = definer(entities_json=items_json)
            parsed = parse_json_payload(prediction.definitions_json, BatchSingletonSchema)
            def_map = {item.id: item.definition.strip() for item in parsed.definitions}
            missing = [i for i in range(len(chunk_keys)) if i not in def_map]
            if missing:
                print(
                    f"WARNING: chunk {start}-{start + len(chunk_keys)} singleton definer "
                    f"omitted {len(missing)}/{len(chunk_keys)} ids: {missing[:10]}"
                )
            for i, key in enumerate(chunk_keys):
                definitions[key] = def_map.get(i, f"(no definition returned for {contexts[key]['text']})")
            print(f"  chunk {start}-{start + len(chunk_keys)}: {len(chunk_keys) - len(missing)} definitions OK")
    return definitions


async def main() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings)

    run_files = sorted(glob.glob(RUN_GLOB))
    selected = [p for p in run_files if Path(p).stem not in EXCLUDED_RUNS]
    overlap = [p for p in run_files if Path(p).stem in EXCLUDED_RUNS and p not in selected]
    assert len(overlap) == len(EXCLUDED_RUNS), (
        f"Expected to exclude exactly {len(EXCLUDED_RUNS)} runs, actually excluded {len(overlap)} -- "
        "log directory contents may have drifted from what OI-5 gold set prep used. Fix EXCLUDED_RUNS "
        "before proceeding, do not silently continue."
    )
    assert not (set(Path(p).stem for p in selected) & EXCLUDED_RUNS), "Overlap with excluded (test-source) runs detected"
    print(f"Selected {len(selected)}/{len(run_files)} runs (excluded {len(overlap)} already used for OI-5 gold set)")

    all_claims = load_claims_from_logs(selected)
    print(f"Loaded {len(all_claims)} claims")

    groups, contexts = group_exact_match(all_claims)
    keys = list(groups.keys())
    print(f"{len(keys)} unique (entity_type, normalized text) groups after exact-match dedup")

    definitions = define_singletons_chunked(keys, contexts, settings)

    vectors = await embedder.embed_texts([definitions[key] for key in keys])
    vector_by_key = dict(zip(keys, vectors))

    candidate_pairs: list[tuple[tuple[str, str], tuple[str, str], float]] = []
    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1 :]:
            if key_a[0] != key_b[0]:
                continue
            sim = _cosine_similarity(vector_by_key[key_a], vector_by_key[key_b])
            if sim >= _CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD:
                candidate_pairs.append((key_a, key_b, sim))

    print(f"{len(candidate_pairs)} candidate pairs after cosine >= {_CONCEPT_ALIGNMENT_SIMILARITY_THRESHOLD}")
    candidate_pairs.sort(key=lambda t: -t[2])

    out = [
        {
            "similarity": round(sim, 4),
            "mention_a": {**contexts[key_a], "definition": definitions[key_a]},
            "mention_b": {**contexts[key_b], "definition": definitions[key_b]},
        }
        for key_a, key_b, sim in candidate_pairs
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(out)} candidate pairs to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
