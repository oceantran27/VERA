"""Throwaway helper, Phase 1 (sampling step) of
`.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md`.

Stratified sample from `concept_alignment_candidate_pool_expansion.json` (11976
pairs, 18 runs) for manual annotation. Deliberately OVERSAMPLES two heuristic
buckets relative to their natural frequency in the pool -- per the plan's Phase 1
note, doing this at sampling time (before annotation) is cheaper than annotating
a purely random sample and discovering afterward that rare classes (esp.
A_SUBSUMES_B/B_SUBSUMES_A, the thinnest classes in the existing 30-pair gold set)
don't hit the >=8-10-per-class-per-split floor required by Phase 2.

Heuristics (NOT gold labels -- oversampling only changes which pairs get read
and annotated, the actual verdict is still assigned independently in Phase 1's
next step):
  - "subsumption-like": normalized mention_a.text is a substring of
    normalized mention_b.text or vice versa (a cheap proxy for
    general/specific phrasing, e.g. "quantization" vs "quantization
    techniques") -- 308/11976 pairs in the pool.
  - "low-similarity" (0.75-0.80 bucket): near the cosine floor -- most likely
    to contain hard UNRELATED-but-same-topic cases per
    `.claude/reviews/archive/concept_alignment_relational_step_review.md` mục 9.
  - "general": everything else, stratified across the remaining similarity
    range, for typical SAME_CONCEPT/UNRELATED diversity.

Per-run cap avoids 1-2 large runs dominating the sample (pool sizes per run are
known to be very uneven, see plan Phase 2.1).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

POOL_PATH = Path("app/evaluation/data/concept_alignment_candidate_pool_expansion.json")
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_expansion_sample_unlabeled.json")

SEED = 20260922
TARGET_SUBSUMPTION = 60
TARGET_LOW_SIM = 60
TARGET_GENERAL = 60
PER_RUN_CAP = 20  # a pair counts against both mention_a's and mention_b's run


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def is_subsumption_like(pair: dict) -> bool:
    a, b = norm(pair["mention_a"]["text"]), norm(pair["mention_b"]["text"])
    return a != b and (a in b or b in a)


def sample_with_run_cap(candidates: list[dict], target: int, rng: random.Random, run_counts: Counter) -> list[dict]:
    rng.shuffle(candidates)
    picked = []
    for pair in candidates:
        if len(picked) >= target:
            break
        runs = {pair["mention_a"]["source_run"], pair["mention_b"]["source_run"]}
        if any(run_counts[r] >= PER_RUN_CAP for r in runs):
            continue
        picked.append(pair)
        for r in runs:
            run_counts[r] += 1
    return picked


def main() -> None:
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    run_counts: Counter = Counter()

    subsumption_pool = [p for p in pool if is_subsumption_like(p)]
    low_sim_pool = [p for p in pool if 0.75 <= p["similarity"] < 0.80 and p not in subsumption_pool]
    general_pool = [p for p in pool if p not in subsumption_pool and p not in low_sim_pool]

    print(f"pools: subsumption-like={len(subsumption_pool)} low-sim={len(low_sim_pool)} general={len(general_pool)}")

    picked_subsumption = sample_with_run_cap(subsumption_pool, TARGET_SUBSUMPTION, rng, run_counts)
    picked_low_sim = sample_with_run_cap(low_sim_pool, TARGET_LOW_SIM, rng, run_counts)
    picked_general = sample_with_run_cap(general_pool, TARGET_GENERAL, rng, run_counts)

    print(
        f"picked: subsumption-like={len(picked_subsumption)} low-sim={len(picked_low_sim)} "
        f"general={len(picked_general)} total={len(picked_subsumption) + len(picked_low_sim) + len(picked_general)}"
    )
    print(f"runs touched: {len(run_counts)}/18, max per-run count: {max(run_counts.values())}")

    combined = picked_subsumption + picked_low_sim + picked_general
    out = []
    for i, pair in enumerate(combined):
        out.append(
            {
                "candidate_id": f"E{i + 1:03d}",
                "sample_bucket": (
                    "subsumption_like" if pair in picked_subsumption
                    else "low_similarity" if pair in picked_low_sim
                    else "general"
                ),
                **pair,
            }
        )

    OUTPUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(out)} unlabeled candidates to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
