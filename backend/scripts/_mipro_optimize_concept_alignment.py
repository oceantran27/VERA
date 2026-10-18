# FROZEN (DEC-EVAL-05): imports the removed 4-class relational definer; not runnable after the Phase 2 P3 rewrite.
"""Phase 6 of `.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md`:
MIPROv2 optimization of the SAME compound module as Phase 5 GEPA
(`singleton_definer` + `relational_definer`, jointly optimized against Step 4
accuracy). Run separately/sequentially after GEPA per user decision
23/09/2026 -- GEPA rung 0 (gpt-4o) came back negative (within noise on test,
worse than zero-shot on legacy), and critically only touched instructions
(demos stayed empty) while the single strongest lever found so far is the
hand-written 7-exemplar few-shot for `relational_definer` (production7 config:
69.9%/73.3% vs GEPA's 54.5%/65.6%). MIPROv2 optimizes instructions AND
bootstraps few-shot demos jointly -- addresses exactly the lever GEPA's
default config left untouched.

task_lm = gpt-4.1-mini (unchanged). prompt_model = gpt-4o (Phase 3 rung 0,
same rung as the GEPA run for a fair apples-to-apples comparison).

Entirely separate from `ConceptAlignmentAgent` in `app/services/pipeline.py`.
"""

from __future__ import annotations

import argparse
import json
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
)

DATA_DIR = Path("app/evaluation/data")
PROMPT_MODEL = "openai/gpt-4o"  # Phase 3 rung 0, same as GEPA run


class ConceptDefinitionAndRelationModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.singleton_definer = dspy.Predict(BatchSingletonDefinitionSignature)
        self.relational_definer = dspy.Predict(RelationalDefinitionSignature)

    def forward(
        self,
        mention_a_text: str,
        mention_a_entity_type: str,
        mention_a_context_claim: str,
        mention_b_text: str,
        mention_b_entity_type: str,
        mention_b_context_claim: str,
    ) -> dspy.Prediction:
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
            mention_a_text=mention_a_text,
            mention_a_definition=definition_a,
            mention_b_text=mention_b_text,
            mention_b_definition=definition_b,
        )
        parsed_rel = parse_json_payload(rel_pred.decision_json, RelationalDefinitionSchema)
        return dspy.Prediction(
            verdict=parsed_rel.verdict,
            relation_description=parsed_rel.relation_description,
            definition_a=definition_a,
            definition_b=definition_b,
        )


def load_examples(path: Path) -> list[dspy.Example]:
    pairs = json.loads(path.read_text(encoding="utf-8"))
    examples = []
    for p in pairs:
        ex = dspy.Example(
            mention_a_text=p["mention_a"]["text"],
            mention_a_entity_type=p["mention_a"]["entity_type"],
            mention_a_context_claim=p["mention_a"]["context_claim"],
            mention_b_text=p["mention_b"]["text"],
            mention_b_entity_type=p["mention_b"]["entity_type"],
            mention_b_context_claim=p["mention_b"]["context_claim"],
            gold_verdict=p["gold_verdict"],
        ).with_inputs(
            "mention_a_text", "mention_a_entity_type", "mention_a_context_claim",
            "mention_b_text", "mention_b_entity_type", "mention_b_context_claim",
        )
        examples.append(ex)
    return examples


def concept_alignment_metric(gold: dspy.Example, pred: dspy.Prediction, trace=None) -> bool:
    return getattr(pred, "verdict", None) == gold.gold_verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", default="light", choices=["light", "medium", "heavy"])
    parser.add_argument("--prompt-model", default=PROMPT_MODEL)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--max-bootstrapped-demos", type=int, default=4)
    parser.add_argument("--max-labeled-demos", type=int, default=4)
    parser.add_argument("--log-dir", default="logs/mipro_concept_alignment")
    args = parser.parse_args()

    settings = get_settings()
    task_lm = _build_lm(settings)
    dspy.settings.configure(lm=task_lm)
    print(f"task_lm = {task_lm.model}")

    prompt_model = dspy.LM(model=args.prompt_model, temperature=1.0, cache=False)
    print(f"prompt_model = {args.prompt_model}")

    trainset = load_examples(DATA_DIR / "concept_alignment_split_train.json")
    valset = load_examples(DATA_DIR / "concept_alignment_split_val.json")
    print(f"trainset={len(trainset)} valset={len(valset)}")

    # leak-guard: demos are bootstrapped only from trainset; verify zero overlap
    # of underlying pair identity with the frozen test set (train/val/test were
    # already split disjoint by paper in Phase 2, this is a belt-and-suspenders check).
    test_pairs = json.loads((DATA_DIR / "concept_alignment_split_test.json").read_text(encoding="utf-8"))
    test_keys = {(p["mention_a"]["text"], p["mention_b"]["text"]) for p in test_pairs}
    train_pairs = json.loads((DATA_DIR / "concept_alignment_split_train.json").read_text(encoding="utf-8"))
    train_keys = {(p["mention_a"]["text"], p["mention_b"]["text"]) for p in train_pairs}
    overlap = test_keys & train_keys
    assert not overlap, f"Leak-guard violated: {len(overlap)} pairs shared between train and test"
    print("Leak-guard OK: 0 pair overlap between train and test")

    student = ConceptDefinitionAndRelationModule()

    mipro = dspy.MIPROv2(
        metric=concept_alignment_metric,
        prompt_model=prompt_model,
        task_model=task_lm,
        auto=args.auto,
        max_bootstrapped_demos=args.max_bootstrapped_demos,
        max_labeled_demos=args.max_labeled_demos,
        seed=args.seed,
        track_stats=True,
        log_dir=args.log_dir,
    )

    optimized = mipro.compile(
        student=student,
        trainset=trainset,
        valset=valset,
        requires_permission_to_run=False,
    )

    out_dir = Path("logs/mipro_concept_alignment_result")
    out_dir.mkdir(parents=True, exist_ok=True)
    optimized.save(str(out_dir / "optimized_program.json"))
    print(f"Saved optimized program to {out_dir / 'optimized_program.json'}")

    print("\n--- Optimized singleton_definer instructions ---")
    print(optimized.singleton_definer.signature.instructions)
    print(f"singleton_definer demos: {len(optimized.singleton_definer.demos)}")
    print("\n--- Optimized relational_definer instructions ---")
    print(optimized.relational_definer.signature.instructions)
    print(f"relational_definer demos: {len(optimized.relational_definer.demos)}")


if __name__ == "__main__":
    main()
