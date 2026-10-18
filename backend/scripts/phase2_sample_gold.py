"""Phase 2b step 2: pick the pairs the human will label.

  test  = the pre-labeled test-run pairs, same-paper pairs capped at MAX_SAME_PAPER_SHARE
  audit = the pre-labeled band sample, same-paper pairs capped the same way
  dev   = 100 pairs (at most DEV_MAX_PER_RUN per question, same-paper capped) from the Gemini-labeled dev candidates, stratified by the MODEL label
          (floor of 25 SAME_CONCEPT and 25 PARENT_CHILD where available, rest NO_RELATION)
          with at least 10 Metric pairs when enough exist. Stratifying on the model label
          is only a sampling aid: the gold label is always the human's.

Usage: python scripts/phase2_sample_gold.py
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import (  # noqa: E402
    LABELS,
    MAX_SAME_PAPER_SHARE,
    PHASE2_DIR,
    SEED,
    backup_once,
    cap_same_paper,
    is_same_paper,
    load_json,
    save_json,
)

DEV_SIZE = 100
FLOOR_PER_POSITIVE_CLASS = 25
MIN_METRIC = 10
DEV_MAX_PER_RUN = 6  # no question contributes more than this many dev pairs


def sample_dev(candidates: list[dict], rng: random.Random) -> list[dict]:
    """Class floors, a Metric minimum, a per-question cap and a same-paper cap, in that order of filling."""
    by_label = {label: [p for p in candidates if p["model_label"] == label] for label in LABELS}
    for rows in by_label.values():
        rng.shuffle(rows)

    def is_metric(p: dict) -> bool:
        return p["mention_a"]["entity_type"] == "Metric"

    chosen: list[dict] = []
    per_run: Counter = Counter()
    max_same = int(MAX_SAME_PAPER_SHARE * DEV_SIZE)
    same_count = 0

    def take(rows: list[dict], limit: int) -> None:
        nonlocal same_count
        taken = 0
        for p in rows:
            if taken >= limit or len(chosen) >= DEV_SIZE:
                break
            if p in chosen or per_run[p.get("run_id")] >= DEV_MAX_PER_RUN:
                continue
            if is_same_paper(p):
                if same_count >= max_same:
                    continue
                same_count += 1
            per_run[p.get("run_id")] += 1
            chosen.append(p)
            taken += 1

    for label in ("SAME_CONCEPT", "PARENT_CHILD"):
        take(by_label[label], FLOOR_PER_POSITIVE_CLASS)
    metric_need = MIN_METRIC - sum(1 for p in chosen if is_metric(p))
    take([p for p in by_label["NO_RELATION"] if is_metric(p)], max(metric_need, 0))
    take(by_label["NO_RELATION"], DEV_SIZE)
    return chosen


def floor_warnings(dev: list[dict]) -> list[str]:
    """Constraints the dev sample failed to meet (reported, never relaxed automatically)."""
    labels = Counter(p["model_label"] for p in dev)
    warnings = [
        f"dev has only {labels[label]} {label} pairs (floor {FLOOR_PER_POSITIVE_CLASS})"
        for label in ("SAME_CONCEPT", "PARENT_CHILD")
        if labels[label] < FLOOR_PER_POSITIVE_CLASS
    ]
    metric = sum(1 for p in dev if p["mention_a"]["entity_type"] == "Metric")
    if metric < MIN_METRIC:
        warnings.append(f"dev has only {metric} Metric pairs (minimum {MIN_METRIC})")
    if len(dev) < DEV_SIZE:
        warnings.append(f"dev has only {len(dev)} pairs (target {DEV_SIZE})")
    return warnings


def describe(name: str, rows: list[dict]) -> None:
    labels = Counter(p["model_label"] for p in rows)
    types = Counter(p["mention_a"]["entity_type"] for p in rows)
    same = sum(1 for p in rows if is_same_paper(p))
    runs = Counter(p.get("run_id") for p in rows)
    print(
        f"{name}: n={len(rows)} model_labels={dict(labels)} entity_types={dict(types)} "
        f"same_paper={same} ({same / max(len(rows), 1):.0%}) runs={len(runs)} top_runs={runs.most_common(3)}"
    )


def main() -> None:
    rng = random.Random(SEED)
    backup_once(["selected_test.json", "selected_audit.json", "selected_dev.json"])
    test = cap_same_paper(load_json(PHASE2_DIR / "prelabel_test.json"), MAX_SAME_PAPER_SHARE, rng)
    audit = cap_same_paper(load_json(PHASE2_DIR / "prelabel_audit.json"), MAX_SAME_PAPER_SHARE, rng)
    dev = sample_dev(load_json(PHASE2_DIR / "prelabel_dev_candidates.json"), rng)

    save_json(PHASE2_DIR / "selected_test.json", test)
    save_json(PHASE2_DIR / "selected_audit.json", audit)
    save_json(PHASE2_DIR / "selected_dev.json", dev)
    describe("test", test)
    describe("audit", audit)
    describe("dev", dev)
    for warning in floor_warnings(dev):
        print(f"WARNING: {warning}")
    total = len(test) + len(audit) + len(dev)
    print(f"Total pairs for the human: {total} (about 20% = {round(total * 0.2)} labeled blind)")


if __name__ == "__main__":
    main()
