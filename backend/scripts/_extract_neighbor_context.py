"""Phase 1 of `.claude/plans/concept_alignment_neighbor_context_plan.md`: for each of
the 30 OI-5 gold pairs, re-parse the original `logs/pipeline_runs/{source_run}.md` log
to find each mention's `context_claim` position within its paper's claim list, then
extract neighbor claims for 2 window variants:

  - Variant A ("1 truoc + 1 sau"): claims[i-1] + claims[i+1]
  - Variant B ("2 sau"): claims[i+1] + claims[i+2]

Boundary handling (per user decision 21/09/2026): if the mention's claim is the
paper's FIRST claim, use 2 claims after instead (regardless of variant); if it's the
LAST claim, use 2 claims before instead. Partial shortfalls (e.g. only 1 available on
the intended side, not fully 0) are NOT backfilled from the other side -- just use
what's available on that side (see plan's "quyet dinh toi tu dua ra" section).

Throwaway script; output feeds Phase 2 (regenerate definitions), not committed as
part of the evaluation framework.
"""

from __future__ import annotations

import json
from pathlib import Path

import glob

from _build_concept_alignment_candidates import PAPER_HEADER_RE, CLAIMS_BLOCK_RE  # noqa: E402

GOLD_PATH = Path("app/evaluation/data/concept_alignment_gold_pairs.json")
OUTPUT_PATH = Path(
    r"C:/Users/daidu/AppData/Local/Temp/claude/C--Projects-vera/"
    r"14e9e764-314e-4b36-ba37-c61ee85ed811/scratchpad/neighbor_context.json"
)

# NOTE: the final gold_pairs.json only kept ONE `source_run` at the pair level (taken
# from mention_a when the file was built) -- mention_b's own source_run was dropped.
# For cross-paper pairs (the majority -- this is cross-document concept alignment)
# mention_b's paper often lives in a DIFFERENT run. Rather than trust the stored
# `source_run`, we build a global paper_id -> (run_id, claims) index across ALL run
# logs and look up each mention by its own `paper_id`, which is reliable.
RUN_GLOB = "logs/pipeline_runs/run_20260914_*.md"


def load_paper_claims(run_id: str) -> dict[str, list[dict]]:
    """Returns {paper_id: [claim_dict, ...]} in original abstract order, for one run log."""
    log_path = Path(f"logs/pipeline_runs/{run_id}.md")
    text = log_path.read_text(encoding="utf-8")
    paper_matches = list(PAPER_HEADER_RE.finditer(text))
    claims_by_paper: dict[str, list[dict]] = {}
    for i, pm in enumerate(paper_matches):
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
        if claims:
            paper_id = claims[0]["paper_id"]
            claims_by_paper[paper_id] = claims
    return claims_by_paper


def build_global_paper_index() -> dict[str, tuple[str, list[dict]]]:
    """{paper_id: (run_id, claims)} across ALL 24 real baseline runs, not just the 6
    originally sampled for the candidate pool -- a mention's paper may be one of the
    other 18, so this must not be restricted to the original 6."""
    index: dict[str, tuple[str, list[dict]]] = {}
    for path in sorted(glob.glob(RUN_GLOB)):
        run_id = Path(path).stem
        for paper_id, claims in load_paper_claims(run_id).items():
            index.setdefault(paper_id, (run_id, claims))
    return index


def find_claim_index(paper_claims: list[dict], claim_text: str) -> int | None:
    for i, c in enumerate(paper_claims):
        if c["text"] == claim_text:
            return i
    return None


def neighbor_variant_a(claims: list[dict], i: int) -> tuple[str, str]:
    """1 before + 1 after; flips to 2-after / 2-before at paper boundaries."""
    n = len(claims)
    has_before = i - 1 >= 0
    has_after = i + 1 < n
    if not has_before and has_after:
        # First claim -> 2 after.
        after = [claims[j]["text"] for j in (i + 1, i + 2) if 0 <= j < n and j != i]
        return "", " ".join(after)
    if has_before and not has_after:
        # Last claim -> 2 before.
        before = [claims[j]["text"] for j in (i - 2, i - 1) if 0 <= j < n]
        return " ".join(before), ""
    before = claims[i - 1]["text"] if has_before else ""
    after = claims[i + 1]["text"] if has_after else ""
    return before, after


def neighbor_variant_b(claims: list[dict], i: int) -> tuple[str, str]:
    """2 after by default; flips to 2-before only when the claim is the paper's last
    (0 available after). A partial shortfall (only 1 available after) is NOT backfilled
    from before -- uses just that 1 claim, per the plan's explicit scope decision."""
    n = len(claims)
    has_after = i + 1 < n
    if not has_after:
        before = [claims[j]["text"] for j in (i - 2, i - 1) if 0 <= j < n]
        return " ".join(before), ""
    after = [claims[j]["text"] for j in (i + 1, i + 2) if 0 <= j < n]
    return "", " ".join(after)


def main() -> None:
    gold_pairs = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    print("Building global paper_id index across all real baseline runs...")
    paper_index = build_global_paper_index()
    print(f"Indexed {len(paper_index)} unique papers across {len(set(r for r, _ in paper_index.values()))} runs")

    results: dict[str, dict] = {}
    unresolved: list[str] = []

    for pair in gold_pairs:
        pair_id = pair["pair_id"]
        results[pair_id] = {}
        for side in ("mention_a", "mention_b"):
            mention = pair[side]
            paper_id = mention["paper_id"]
            claim_text = mention["context_claim"]

            entry = paper_index.get(paper_id)
            if entry is None:
                unresolved.append(f"{pair_id}/{side}: paper_id={paper_id} not found in any indexed run")
                continue
            run_id, paper_claims = entry

            idx = find_claim_index(paper_claims, claim_text)
            if idx is None:
                unresolved.append(f"{pair_id}/{side}: claim text not found in paper {paper_id}")
                continue

            before_a, after_a = neighbor_variant_a(paper_claims, idx)
            before_b, after_b = neighbor_variant_b(paper_claims, idx)

            results[pair_id][side] = {
                "claim_index": idx,
                "paper_claim_count": len(paper_claims),
                "variant_before_after": {"context_before": before_a, "context_after": after_a},
                "variant_two_after": {"context_before": before_b, "context_after": after_b},
            }

    print(f"Resolved: {sum(len(v) for v in results.values())}/{2 * len(gold_pairs)} mentions")
    if unresolved:
        print(f"UNRESOLVED ({len(unresolved)}):")
        for u in unresolved:
            print(f"  - {u}")

    unresolved_ratio = len(unresolved) / (2 * len(gold_pairs))
    if unresolved_ratio > 0.10:
        print(f"\n[STOP] {unresolved_ratio*100:.1f}% mentions unresolved (> 10% threshold) -- per plan, halting for user decision.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote neighbor context for {len(results)} pairs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
