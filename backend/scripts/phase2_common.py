"""Shared constants/helpers for the Phase 2b goldset scripts (research tooling)."""

from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path("app/evaluation/data")
PHASE2_DIR = DATA_DIR / "phase2"
CACHE_DIR = PHASE2_DIR / "run_cache"

TEST_RUNS = ["Q44", "Q08", "Q38"]  # user decision 2026-10-11 (Phase 2a checkpoint)
P3_THRESHOLD = 0.85  # blocking threshold used by P3 and the goldset
AUDIT_LOW = 0.75  # lower edge of the audited band [0.75, 0.85)
LABELS = ("SAME_CONCEPT", "PARENT_CHILD", "NO_RELATION")
SEED = 17
MAX_SAME_PAPER_SHARE = 0.25  # cap on pairs whose two mentions come from the same paper (rebalance 2026-10-11)


def mention_key(entity_type: str, text: str) -> tuple[str, str]:
    """Same key the pipeline uses (`_mention_key`): (entity_type, normalized text)."""
    return (entity_type, text.strip().lower())


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def all_run_ids() -> list[str]:
    return sorted(p.stem.removeprefix("pool_") for p in PHASE2_DIR.glob("pool_*.json"))


def load_pool(run_id: str) -> dict:
    return load_json(PHASE2_DIR / f"pool_{run_id}.json")


def run_paper_ids(run_id: str) -> set[str]:
    cache = load_json(CACHE_DIR / f"{run_id}.json")
    return {p["id"] for p in cache["papers"]}


def is_same_paper(pair: dict) -> bool:
    return bool(set(pair["mention_a"]["paper_ids"]) & set(pair["mention_b"]["paper_ids"]))


def cap_same_paper(pairs: list[dict], max_share: float, rng: random.Random) -> list[dict]:
    """Keep every cross-paper pair and sample same-paper pairs so their share stays <= max_share."""
    cross = [p for p in pairs if not is_same_paper(p)]
    same = [p for p in pairs if is_same_paper(p)]
    max_same = int(max_share * len(cross) / (1 - max_share))
    keep = {p["pair_id"] for p in rng.sample(same, min(len(same), max_same))}
    return [p for p in pairs if not is_same_paper(p) or p["pair_id"] in keep]


def backup_once(names: list[str], label: str = "_before_rebalance") -> None:
    """Copy existing phase2 files into PHASE2_DIR/label before they are overwritten (never overwrites a backup)."""
    dest = PHASE2_DIR / label
    for name in names:
        src = PHASE2_DIR / name
        if src.exists() and not (dest / name).exists():
            dest.mkdir(parents=True, exist_ok=True)
            (dest / name).write_bytes(src.read_bytes())


def maybe_swap(pair: dict, seed: int = SEED) -> dict:
    """Randomly swap mention A/B (deterministic per pair_id) so label position carries no signal."""
    rng = random.Random(f"{seed}:{pair['pair_id']}")
    if rng.random() < 0.5:
        pair = {**pair, "mention_a": pair["mention_b"], "mention_b": pair["mention_a"], "swapped": True}
    else:
        pair = {**pair, "swapped": False}
    return pair
