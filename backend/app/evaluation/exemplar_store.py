from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class ExemplarItem(BaseModel):
    id: str
    domain: str
    premise: str
    hypothesis: str
    verdict: str
    reasoning: str


class FixedExemplarStore:
    """Fixed Few-Shot NLI exemplar pool (rq1_spec.md §1 Global Constraints; OI-1
    checklist item 2) — always returns the same deterministic exemplars, never
    picked per-query. Replaces the earlier retrieval-augmented (embedding top-k)
    approach, which was never the project default.

    Restricted to `domain == "cs"` (Global Constraints: CS/AI throughout RQ1; the
    Tier 2 gold set is CS-only). The current exemplar data only has 2 CS items per
    verdict label (SUPPORTS/CONTRADICTS/NEUTRAL) — short of the spec's "3-5 per
    label" target — because no more CS-domain exemplars have been curated yet.
    Not fabricated; `per_verdict` is a cap that takes effect once more are added.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        per_verdict: int = 5,
    ) -> None:
        self.data_dir = data_dir or (Path(__file__).parent / "data" / "exemplars")
        self.per_verdict = per_verdict
        self.exemplars: list[ExemplarItem] = []

    def load_exemplars(self) -> list[ExemplarItem]:
        """Load JSON exemplar files from disk, keep only CS-domain items, and cap
        to `per_verdict` items per verdict label in a fixed, deterministic order.
        """
        items: list[ExemplarItem] = []
        for filename in ["scinli_exemplars.json", "mismatched_exemplars.json"]:
            file_path = self.data_dir / filename
            if file_path.exists():
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for entry in data:
                        item = ExemplarItem.model_validate(entry)
                        if item.domain == "cs":
                            items.append(item)

        capped: list[ExemplarItem] = []
        count_by_verdict: dict[str, int] = {}
        for item in items:
            seen = count_by_verdict.get(item.verdict, 0)
            if seen >= self.per_verdict:
                continue
            capped.append(item)
            count_by_verdict[item.verdict] = seen + 1

        self.exemplars = capped
        return capped

    def get_exemplars(self, k: Optional[int] = None) -> list[ExemplarItem]:
        """Return the fixed exemplar set, optionally capped to the first `k`."""
        if not self.exemplars:
            self.load_exemplars()
        return self.exemplars[:k] if k is not None else list(self.exemplars)
