"""Throwaway helper, Phase 1 supplementary round (targeted B_SUBSUMES_A shortage
fix) for `.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md`.

The first 180-pair sample (see `_sample_expansion_candidates.py`) yielded only
19 total B_SUBSUMES_A pairs across legacy+new (mathematically insufficient for
the >=8-10-per-split floor in Phase 2 -- 3x8=24 > 19). Annotation of the first
"subsumption_like" bucket showed a 12/60 = 20% B_SUBSUMES_A yield rate within
that heuristic bucket specifically (vs ~0 in low_similarity/general buckets) --
so this supplementary round draws ONLY from the remaining unused
subsumption-like pool to efficiently target more B_SUBSUMES_A (and, as a
welcome side effect, more A_SUBSUMES_B) samples.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

POOL_PATH = Path("app/evaluation/data/concept_alignment_candidate_pool_expansion.json")
ALREADY_SAMPLED_PATH = Path("app/evaluation/data/concept_alignment_expansion_sample_unlabeled.json")
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_expansion_supplement_unlabeled.json")

SEED = 20260923
TARGET = 100
PER_RUN_CAP = 25


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def is_subsumption_like(pair: dict) -> bool:
    a, b = norm(pair["mention_a"]["text"]), norm(pair["mention_b"]["text"])
    return a != b and (a in b or b in a)


def pair_key(pair: dict) -> tuple:
    return (pair["mention_a"]["text"], pair["mention_a"]["paper_id"], pair["mention_b"]["text"], pair["mention_b"]["paper_id"])


def main() -> None:
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    already = json.loads(ALREADY_SAMPLED_PATH.read_text(encoding="utf-8"))
    already_keys = {pair_key(p) for p in already}

    remaining_subsumption = [
        p for p in pool if is_subsumption_like(p) and pair_key(p) not in already_keys
    ]
    print(f"remaining unused subsumption-like candidates: {len(remaining_subsumption)}")

    rng = random.Random(SEED)
    rng.shuffle(remaining_subsumption)

    run_counts: dict = {}
    picked = []
    for pair in remaining_subsumption:
        if len(picked) >= TARGET:
            break
        runs = {pair["mention_a"]["source_run"], pair["mention_b"]["source_run"]}
        if any(run_counts.get(r, 0) >= PER_RUN_CAP for r in runs):
            continue
        picked.append(pair)
        for r in runs:
            run_counts[r] = run_counts.get(r, 0) + 1

    print(f"picked {len(picked)} supplementary candidates, {len(run_counts)} runs touched")

    out = []
    for i, pair in enumerate(picked):
        out.append({
            "candidate_id": f"S{i + 1:03d}",
            "sample_bucket": "subsumption_like_supplement",
            **pair,
        })
    OUTPUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(out)} unlabeled supplementary candidates to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
