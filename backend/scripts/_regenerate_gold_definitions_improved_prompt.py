"""Regenerate Step-2 (`singleton_definer`) definitions for all 60 mentions in the OI-5
gold set using `ImprovedSingletonDefinitionSignature` (better prompt + few-shot,
SAME context_claim as the original -- no neighbor claims, isolating the prompt-quality
variable from the already-tested-and-rejected context-window variable).

Keeps `gold_verdict`/`annotator_note`/`pair_id`/`similarity` identical to the original
gold set, only replaces `definition`. Writes 1 new gold-set file; the original
`concept_alignment_gold_pairs.json` is never touched. Throwaway script, not part of
the evaluation framework.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy  # noqa: F401  # Must precede dspy import to avoid its lazy_import circular dependency
import dspy

from app.config import get_settings
from app.llm import dspy_context, parse_json_payload
from app.services.pipeline import (
    BatchSingletonSchema,
    ImprovedSingletonDefinitionSignature,
    _improved_singleton_definition_demos,
)

GOLD_PATH = Path("app/evaluation/data/concept_alignment_gold_pairs.json")
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_gold_pairs_improved_step2.json")


def main() -> None:
    settings = get_settings()
    gold_pairs = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    definer = dspy.Predict(ImprovedSingletonDefinitionSignature)
    definer.demos = _improved_singleton_definition_demos()

    flat_refs: list[tuple[dict, str]] = []
    items = []
    for pair in gold_pairs:
        for side in ("mention_a", "mention_b"):
            mention = pair[side]
            items.append(
                {
                    "id": len(items),
                    "entity_text": mention["text"],
                    "entity_type": mention["entity_type"],
                    "context_claim": mention["context_claim"],
                }
            )
            flat_refs.append((pair, side))

    items_json = json.dumps(items, ensure_ascii=False)
    with dspy_context(settings):
        prediction = definer(entities_json=items_json)
    parsed = parse_json_payload(prediction.definitions_json, BatchSingletonSchema)
    def_map = {item.id: item.definition.strip() for item in parsed.definitions}

    missing = [i for i in range(len(items)) if i not in def_map]
    if missing:
        raise RuntimeError(f"Improved singleton definer omitted ids: {missing}")

    new_gold: list[dict] = json.loads(json.dumps(gold_pairs))  # deep copy
    new_gold_by_id = {p["pair_id"]: p for p in new_gold}
    for i, (pair, side) in enumerate(flat_refs):
        new_gold_by_id[pair["pair_id"]][side]["definition"] = def_map[i]

    OUTPUT_PATH.write_text(json.dumps(new_gold, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(new_gold)} pairs to {OUTPUT_PATH}")
    print("Original gold set left untouched:", GOLD_PATH)


if __name__ == "__main__":
    main()
