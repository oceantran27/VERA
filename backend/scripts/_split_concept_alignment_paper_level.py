"""Phase 2 of `.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md`:
paper-level stratified split of the merged labeled pool
(`concept_alignment_all_labeled_pairs.json`) into train/val/test.

Why paper-level, not run-level or pair-level: verified on real data that (a) 38%
of candidate pairs are cross-run, and (b) the candidate-pair graph over `paper_id`
has one giant connected component (116/152 papers) -- so a zero-leakage split
(no path at all between splits) is graph-theoretically impossible here. The
practical substitute (standard in relation-extraction dataset construction):
assign each PAPER to exactly one split, keep only pairs whose BOTH papers land
in the same split, discard cross-split pairs.

Plain per-paper random-restart (tried first) FAILED the plan's own fallback
trigger (Phase 2.2 step 5): with the giant 116-paper component, random
per-paper assignment shatters it across all 3 splits, discarding 120/310
(39%) of pairs and leaving val/test far below the >=8-10/class/split floor
(only 20-22 pairs each). Escalating to the plan's documented fallback: run
greedy-modularity community detection (networkx) on the paper graph first, so
densely-interlinked papers stay together as one atomic unit, THEN random-
restart assigns whole COMMUNITIES (not individual papers) to splits. This
cuts far fewer edges because communities are chosen to minimize inter-
community edges by construction.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

SRC = Path("app/evaluation/data/concept_alignment_all_labeled_pairs.json")
OUT_TRAIN = Path("app/evaluation/data/concept_alignment_split_train.json")
OUT_VAL = Path("app/evaluation/data/concept_alignment_split_val.json")
OUT_TEST = Path("app/evaluation/data/concept_alignment_split_test.json")

VERDICTS = ("SAME_CONCEPT", "A_SUBSUMES_B", "B_SUBSUMES_A", "UNRELATED")
MIN_PER_CLASS_PER_SPLIT = 8
TARGET_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
N_RESTARTS = 20000
SEED = 20260923


def paper_ids_of(pair: dict) -> tuple[str, str]:
    return (pair["mention_a"]["paper_id"], pair["mention_b"]["paper_id"])


def build_communities(pairs: list[dict]) -> list[set[str]]:
    g = nx.Graph()
    for pair in pairs:
        pa, pb = paper_ids_of(pair)
        g.add_node(pa)
        g.add_node(pb)
        if pa != pb:
            if g.has_edge(pa, pb):
                g[pa][pb]["weight"] += 1
            else:
                g.add_edge(pa, pb, weight=1)
    communities = list(greedy_modularity_communities(g, weight="weight"))
    return [set(c) for c in communities]


def try_split(communities: list[set[str]], weights: list[int], rng: random.Random) -> dict[str, str]:
    """Randomly assign whole communities to train/val/test, greedily balancing
    running totals against TARGET_RATIOS (weighted by each community's pair
    count, not just paper count -- pair density varies a lot by community)."""
    order = list(range(len(communities)))
    rng.shuffle(order)
    totals = {"train": 0, "val": 0, "test": 0}
    total_weight = sum(weights)
    assignment: dict[str, str] = {}
    for idx in order:
        # pick the split furthest below its target share
        deficits = {
            name: TARGET_RATIOS[name] * total_weight - totals[name]
            for name in TARGET_RATIOS
        }
        chosen = max(deficits, key=deficits.get)
        for paper in communities[idx]:
            assignment[paper] = chosen
        totals[chosen] += weights[idx]
    return assignment


def filter_pairs(pairs: list[dict], assignment: dict[str, str]) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for pair in pairs:
        pa, pb = paper_ids_of(pair)
        sa, sb = assignment.get(pa), assignment.get(pb)
        if sa is not None and sa == sb:
            splits[sa].append(pair)
    return splits


def class_counts(pairs: list[dict]) -> Counter:
    return Counter(p["gold_verdict"] for p in pairs)


def satisfies_floor(splits: dict[str, list[dict]]) -> bool:
    for pairs in splits.values():
        counts = class_counts(pairs)
        for v in VERDICTS:
            if counts.get(v, 0) < MIN_PER_CLASS_PER_SPLIT:
                return False
    return True


def deviation_score(splits: dict[str, list[dict]], global_ratio: dict[str, float]) -> float:
    worst = 0.0
    for pairs in splits.values():
        total = len(pairs)
        if total == 0:
            return 999.0
        counts = class_counts(pairs)
        for v in VERDICTS:
            worst = max(worst, abs(counts.get(v, 0) / total - global_ratio[v]))
    return worst


def main() -> None:
    pairs = json.loads(SRC.read_text(encoding="utf-8"))
    print(f"Loaded {len(pairs)} labeled pairs")

    global_counts = class_counts(pairs)
    total = sum(global_counts.values())
    global_ratio = {v: global_counts.get(v, 0) / total for v in VERDICTS}
    print("Global class distribution (a,b,c,d):")
    for v in VERDICTS:
        print(f"  {v}: {global_counts.get(v, 0)} ({global_ratio[v]:.1%})")

    communities = build_communities(pairs)
    print(f"\n{len(communities)} communities detected (greedy modularity) over the paper graph")
    print("community sizes (top 10):", sorted((len(c) for c in communities), reverse=True)[:10])

    # weight each community by how many pairs have BOTH endpoints inside it
    # (a better proxy for "cost of splitting this community apart" than paper count)
    community_weight = []
    for c in communities:
        w = sum(1 for p in pairs if paper_ids_of(p)[0] in c and paper_ids_of(p)[1] in c)
        community_weight.append(max(w, 1))

    rng = random.Random(SEED)
    best_splits = None
    best_score = None
    feasible_found = False
    for trial in range(N_RESTARTS):
        assignment = try_split(communities, community_weight, rng)
        splits = filter_pairs(pairs, assignment)
        floor_ok = satisfies_floor(splits)
        score = deviation_score(splits, global_ratio)
        if floor_ok:
            # A floor-satisfying split ALWAYS beats a non-floor-satisfying one,
            # regardless of deviation score -- the first floor_ok trial must
            # unconditionally replace any prior (floor-violating) best_splits,
            # otherwise a low-deviation-but-floor-violating candidate from
            # before feasible_found became True can never be dislodged (a real
            # bug caught during verification: floor-ok splits are inherently
            # more constrained and typically score worse on pure deviation,
            # so `score < best_score` against an unconstrained-best was
            # almost always False).
            if not feasible_found or score < best_score:
                best_score = score
                best_splits = splits
            feasible_found = True
        elif not feasible_found:
            if best_score is None or score < best_score:
                best_score = score
                best_splits = splits

    print(f"\n{N_RESTARTS} restarts tried. Floor (>= {MIN_PER_CLASS_PER_SPLIT}/class/split) satisfied: {feasible_found}")
    print(f"Best deviation score: {best_score:.4f}")

    if feasible_found:
        assert satisfies_floor(best_splits), (
            "INTERNAL BUG: feasible_found=True but the selected best_splits does not "
            "actually satisfy the floor -- do not silently write this split to disk."
        )

    for name in ("train", "val", "test"):
        sp = best_splits[name]
        counts = class_counts(sp)
        print(f"\n{name}: {len(sp)} pairs")
        for v in VERDICTS:
            c = counts.get(v, 0)
            print(f"  {v}: {c} ({c / max(len(sp), 1):.1%})  [global {global_ratio[v]:.1%}]")

    discarded = len(pairs) - sum(len(v) for v in best_splits.values())
    print(f"\nDiscarded (cross-split) pairs: {discarded}/{len(pairs)}")

    OUT_TRAIN.write_text(json.dumps(best_splits["train"], ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_VAL.write_text(json.dumps(best_splits["val"], ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_TEST.write_text(json.dumps(best_splits["test"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_TRAIN}, {OUT_VAL}, {OUT_TEST}")

    if not feasible_found:
        print("\nWARNING: no community-level random-restart seed satisfied the "
              ">=8/class/split floor either -- needs escalation back to the user.")


if __name__ == "__main__":
    main()
