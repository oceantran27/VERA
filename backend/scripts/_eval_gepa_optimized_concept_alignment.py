# FROZEN (DEC-EVAL-05): imports the removed 4-class relational definer; not runnable after the Phase 2 P3 rewrite.
"""Phase 7 (partial) of the GEPA/MIPROv2 optimization plan: evaluate the
GEPA-optimized compound module against 2 baselines, on both the new frozen
test set and the legacy 30-pair snapshot, N=3 trials each for variance
(per the plan's own §5-variance lesson from the review log).

Baselines:
  1. "zero_shot"   -- same compound module GEPA started from (no demos on
                      either predictor) -- isolates GEPA's actual contribution.
  2. "gepa"        -- the saved GEPA-optimized program (instructions only,
                      no demos were bootstrapped in this run).
  3. "production7" -- zero-shot singleton_definer + relational_definer seeded
                      with the CURRENT production 7-exemplar demos
                      (`_relational_definition_demos()`), for context against
                      what's actually deployed today.

Not wired into production; reads pipeline.py read-only for signatures/demos.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy  # noqa: F401
import dspy

from app.config import get_settings
from app.llm import _build_lm, parse_json_payload
from app.services.pipeline import (
    BatchSingletonDefinitionSignature,
    BatchSingletonSchema,
    RelationalDefinitionSignature,
    RelationalDefinitionSchema,
    _relational_definition_demos,
)

DATA_DIR = Path("app/evaluation/data")
VERDICTS = ("SAME_CONCEPT", "A_SUBSUMES_B", "B_SUBSUMES_A", "UNRELATED")


class ConceptDefinitionAndRelationModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.singleton_definer = dspy.Predict(BatchSingletonDefinitionSignature)
        self.relational_definer = dspy.Predict(RelationalDefinitionSignature)

    def forward(self, mention_a_text, mention_a_entity_type, mention_a_context_claim,
                mention_b_text, mention_b_entity_type, mention_b_context_claim):
        items = [
            {"id": 0, "entity_text": mention_a_text, "entity_type": mention_a_entity_type, "context_claim": mention_a_context_claim},
            {"id": 1, "entity_text": mention_b_text, "entity_type": mention_b_entity_type, "context_claim": mention_b_context_claim},
        ]
        def_pred = self.singleton_definer(entities_json=json.dumps(items, ensure_ascii=False))
        parsed_defs = parse_json_payload(def_pred.definitions_json, BatchSingletonSchema)
        def_map = {item.id: item.definition.strip() for item in parsed_defs.definitions}
        definition_a = def_map.get(0, "")
        definition_b = def_map.get(1, "")
        if not definition_a or not definition_b:
            raise ValueError(f"singleton_definer omitted a definition: {def_map}")
        rel_pred = self.relational_definer(
            mention_a_text=mention_a_text, mention_a_definition=definition_a,
            mention_b_text=mention_b_text, mention_b_definition=definition_b,
        )
        parsed_rel = parse_json_payload(rel_pred.decision_json, RelationalDefinitionSchema)
        return dspy.Prediction(verdict=parsed_rel.verdict, definition_a=definition_a, definition_b=definition_b)


def build_module(config: str) -> ConceptDefinitionAndRelationModule:
    mod = ConceptDefinitionAndRelationModule()
    if config == "zero_shot":
        pass
    elif config == "gepa":
        saved = json.loads((Path("logs/gepa_concept_alignment_result") / "optimized_program.json").read_text(encoding="utf-8"))
        mod.singleton_definer.signature = mod.singleton_definer.signature.with_instructions(
            saved["singleton_definer"]["signature"]["instructions"]
        )
        mod.relational_definer.signature = mod.relational_definer.signature.with_instructions(
            saved["relational_definer"]["signature"]["instructions"]
        )
    elif config == "production7":
        mod.relational_definer.demos = _relational_definition_demos()
    elif config == "mipro":
        mod.load(str(Path("logs/mipro_concept_alignment_result") / "optimized_program.json"))
    else:
        raise ValueError(config)
    return mod


def load_pairs(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(mod: ConceptDefinitionAndRelationModule, pairs: list[dict]) -> tuple[float, Counter, list]:
    correct = 0
    confusion: Counter = Counter()
    failures = []
    for p in pairs:
        gold = p["gold_verdict"]
        try:
            pred = mod(
                mention_a_text=p["mention_a"]["text"],
                mention_a_entity_type=p["mention_a"]["entity_type"],
                mention_a_context_claim=p["mention_a"]["context_claim"],
                mention_b_text=p["mention_b"]["text"],
                mention_b_entity_type=p["mention_b"]["entity_type"],
                mention_b_context_claim=p["mention_b"]["context_claim"],
            )
            pred_verdict = pred.verdict
        except Exception as exc:
            pred_verdict = "UNRELATED"  # safe fallback, matches production fault isolation
            failures.append(str(exc)[:200])
        confusion[(gold, pred_verdict)] += 1
        if pred_verdict == gold:
            correct += 1
    return correct / len(pairs), confusion, failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["zero_shot", "gepa", "production7"])
    parser.add_argument("--datasets", nargs="+", default=["test", "legacy"])
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    settings = get_settings()
    dspy.settings.configure(lm=_build_lm(settings))

    dataset_paths = {
        "test": DATA_DIR / "concept_alignment_split_test.json",
        "val": DATA_DIR / "concept_alignment_split_val.json",
        "legacy": DATA_DIR / "concept_alignment_gold_pairs.json",
    }

    results = {}
    for ds_name in args.datasets:
        pairs = load_pairs(dataset_paths[ds_name])
        for config in args.configs:
            scores = []
            all_failures = []
            last_confusion = None
            for trial in range(args.trials):
                mod = build_module(config)
                acc, confusion, failures = evaluate(mod, pairs)
                scores.append(acc)
                all_failures.extend(failures)
                last_confusion = confusion
                print(f"[{ds_name}/{config}] trial {trial + 1}/{args.trials}: {acc:.1%} ({len(pairs)} pairs)")
            mean = sum(scores) / len(scores)
            variance = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
            results[(ds_name, config)] = {"scores": scores, "mean": mean, "std": variance, "n_failures": len(all_failures)}
            print(f"==> [{ds_name}/{config}] mean={mean:.1%} std={variance:.1%} failures={len(all_failures)}")

    print("\n=== SUMMARY ===")
    for (ds_name, config), r in results.items():
        print(f"{ds_name:8s} {config:14s} mean={r['mean']:.1%} std={r['std']:.1%} scores={[f'{s:.1%}' for s in r['scores']]}")

    out_path = Path("app/evaluation/data/concept_alignment_gepa_eval_results.json")
    out_path.write_text(
        json.dumps({f"{k[0]}/{k[1]}": v for k, v in results.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
