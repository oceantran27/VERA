"""Throwaway helper for Phase 1 of
`.claude/plans/concept_alignment_relational_batch_eval_plan.md` (OI-5 gold set prep).

Regenerates ONLY Steps 1-3 of `ConceptAlignmentAgent` (exact-match grouping ->
batched singleton definitions -> embedding-cosine candidate filter) on REAL
`Claim`/`EntityMention` data pulled from past `logs/pipeline_runs/*.md` runs, to
produce a pool of real candidate pairs for hand-curating the OI-5 gold set.

Steps 1-3 are NOT the object under evaluation (only Step 4 `relational_definer`
is, per OI-5) -- reusing their real output here is not circular. This script
does not touch the pipeline's own Step 4 verdicts anywhere.

Not part of the evaluation framework; run once, output feeds manual curation.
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

# Every 4th of the 24 real 2026-09-14 runs -> spans different research questions/topics
# without ballooning the singleton-definer batch past what one LLM call can validate.
RUN_GLOB = "logs/pipeline_runs/run_20260914_*.md"
RUN_STRIDE = 4
MAX_RUNS = 6
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_candidate_pool.json")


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


async def main() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings)

    run_files = sorted(glob.glob(RUN_GLOB))
    selected = run_files[::RUN_STRIDE][:MAX_RUNS]
    print(f"Selected {len(selected)}/{len(run_files)} runs: {[Path(p).name for p in selected]}")

    all_claims = load_claims_from_logs(selected)
    print(f"Loaded {len(all_claims)} claims")

    groups, contexts = group_exact_match(all_claims)
    keys = list(groups.keys())
    print(f"{len(keys)} unique (entity_type, normalized text) groups after exact-match dedup")

    items = [
        {
            "id": i,
            "entity_text": contexts[key]["text"],
            "entity_type": key[0],
            "context_claim": contexts[key]["context_claim"],
        }
        for i, key in enumerate(keys)
    ]
    items_json = json.dumps(items, ensure_ascii=False)

    definer = dspy.Predict(BatchSingletonDefinitionSignature)
    with dspy_context(settings):
        prediction = definer(entities_json=items_json)
    parsed = parse_json_payload(prediction.definitions_json, BatchSingletonSchema)
    def_map = {item.id: item.definition.strip() for item in parsed.definitions}
    missing = [i for i in range(len(keys)) if i not in def_map]
    if missing:
        print(f"WARNING: singleton definer omitted {len(missing)} ids: {missing[:10]}")

    definitions = {
        key: def_map.get(i, f"(no definition returned for {contexts[key]['text']})")
        for i, key in enumerate(keys)
    }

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
