"""Phase 2 of `.claude/plans/concept_alignment_neighbor_context_plan.md`: for each of
the 2 context-window variants (before_after, two_after) whose neighbor claims Phase 1
(`_extract_neighbor_context.py`) already extracted, regenerate the `definition` field
for all 60 mentions (30 gold pairs x 2 sides) via a REAL call to
`ContextEnrichedSingletonDefinitionSignature` -- keeps `gold_verdict`/`annotator_note`/
`pair_id`/`similarity` identical to the original gold set, only replaces `definition`.

Writes 2 new gold-set files; the original `concept_alignment_gold_pairs.json` is never
touched. Throwaway script, not part of the evaluation framework.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy  # noqa: F401  # Must precede dspy import to avoid its lazy_import circular dependency
import dspy

from app.config import get_settings
from app.llm import dspy_context, parse_json_payload
from app.services.pipeline import BatchSingletonSchema, ContextEnrichedSingletonDefinitionSignature

GOLD_PATH = Path("app/evaluation/data/concept_alignment_gold_pairs.json")
NEIGHBOR_CONTEXT_PATH = Path(
    r"C:/Users/daidu/AppData/Local/Temp/claude/C--Projects-vera/"
    r"14e9e764-314e-4b36-ba37-c61ee85ed811/scratchpad/neighbor_context.json"
)
VARIANTS = {
    "before_after": ("variant_before_after", "app/evaluation/data/concept_alignment_gold_pairs_ctx_before_after.json"),
    "two_after": ("variant_two_after", "app/evaluation/data/concept_alignment_gold_pairs_ctx_two_after.json"),
}


def regenerate_variant(
    definer: dspy.Predict,
    gold_pairs: list[dict],
    neighbor_context: dict,
    variant_key: str,
) -> list[dict]:
    # Flatten to 60 items (mention_a/mention_b x 30 pairs), 1 batched LLM call.
    flat_refs: list[tuple[dict, str]] = []  # (pair, side)
    items = []
    for pair in gold_pairs:
        for side in ("mention_a", "mention_b"):
            mention = pair[side]
            ctx = neighbor_context[pair["pair_id"]][side][variant_key]
            items.append(
                {
                    "id": len(items),
                    "entity_text": mention["text"],
                    "entity_type": mention["entity_type"],
                    "context_claim": mention["context_claim"],
                    "context_before": ctx["context_before"],
                    "context_after": ctx["context_after"],
                }
            )
            flat_refs.append((pair, side))

    items_json = json.dumps(items, ensure_ascii=False)
    prediction = definer(entities_json=items_json)
    parsed = parse_json_payload(prediction.definitions_json, BatchSingletonSchema)
    def_map = {item.id: item.definition.strip() for item in parsed.definitions}

    missing = [i for i in range(len(items)) if i not in def_map]
    if missing:
        raise RuntimeError(f"Context-enriched singleton definer omitted ids: {missing}")

    new_gold: list[dict] = [json.loads(json.dumps(p)) for p in gold_pairs]  # deep copy
    new_gold_by_id = {p["pair_id"]: p for p in new_gold}
    for i, (pair, side) in enumerate(flat_refs):
        new_gold_by_id[pair["pair_id"]][side]["definition"] = def_map[i]

    return new_gold


def main() -> None:
    settings = get_settings()
    gold_pairs = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    neighbor_context = json.loads(NEIGHBOR_CONTEXT_PATH.read_text(encoding="utf-8"))

    definer = dspy.Predict(ContextEnrichedSingletonDefinitionSignature)

    for variant_name, (variant_key, output_path) in VARIANTS.items():
        print(f"=== Regenerating definitions for variant: {variant_name} ===")
        with dspy_context(settings):
            new_gold = regenerate_variant(definer, gold_pairs, neighbor_context, variant_key)

        out_path = Path(output_path)
        out_path.write_text(json.dumps(new_gold, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {len(new_gold)} pairs to {out_path}")

    print("\nOriginal gold set left untouched:", GOLD_PATH)


if __name__ == "__main__":
    main()
