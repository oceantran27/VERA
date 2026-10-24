# FROZEN (DEC-EVAL-05): imports the removed 4-class relational definer; not runnable after the Phase 2 P3 rewrite.
"""Phase 4-5 of `.claude/plans/concept_alignment_gepa_mipro_optimization_plan.md`:
GEPA optimization of a COMPOUND module wrapping `BatchSingletonDefinitionSignature`
(Step 2, "singleton_definer") + `RelationalDefinitionSignature` (Step 4,
"relational_definer") -- optimizing both jointly against Step 4 accuracy, per
user decision 23/09/2026 (Phase 0). Runs GEPA only; MIPROv2 (Phase 6) runs
separately afterward per user's sequential-not-simultaneous decision.

Entirely separate from `ConceptAlignmentAgent` in `app/services/pipeline.py` --
does not import or modify it, does not touch production. Reuses only the two
`dspy.Signature`s and their Pydantic schemas, imported read-only.

task_lm = gpt-4.1-mini (Global Constraints, unchanged).
reflection_lm = gpt-4o (Phase 3 escalation ladder rung 0, per user decision).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy  # noqa: F401  # Must precede dspy import to avoid its lazy_import circular dependency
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
VERDICTS = ("SAME_CONCEPT", "A_SUBSUMES_B", "B_SUBSUMES_A", "UNRELATED")

REFLECTION_MODEL = "openai/gpt-4o"  # Phase 3 rung 0


class ConceptDefinitionAndRelationModule(dspy.Module):
    """Compound program: Step 2 (singleton definitions for the pair's 2 mentions,
    batched exactly like production) -> Step 4 (relational verdict). Both
    `dspy.Predict` instances are exposed as named attributes so GEPA/MIPROv2 can
    address and optimize each one individually within the joint compile."""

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
            {
                "id": 0,
                "entity_text": mention_a_text,
                "entity_type": mention_a_entity_type,
                "context_claim": mention_a_context_claim,
            },
            {
                "id": 1,
                "entity_text": mention_b_text,
                "entity_type": mention_b_entity_type,
                "context_claim": mention_b_context_claim,
            },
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


def _feedback_for(gold: str, pred_verdict: str) -> str:
    """Rule-based feedback -- NO extra LLM call, per Phase 4 of the plan. Maps
    directly onto the 3 known error patterns from
    `.claude/reviews/archive/concept_alignment_relational_step_review.md` (mục 7, 9)."""
    if gold == pred_verdict:
        return f"Correct: gold and predicted verdict both '{gold}'."
    if gold == "UNRELATED":
        return (
            f"Wrong: predicted '{pred_verdict}' but gold is UNRELATED. These two concepts "
            "share a topic or superficial similarity but are NOT in a hierarchy and are NOT "
            "the same concept -- do not force a general/specific or identity relationship "
            "when the definitions describe genuinely independent concepts."
        )
    if gold in ("A_SUBSUMES_B", "B_SUBSUMES_A") and pred_verdict in ("A_SUBSUMES_B", "B_SUBSUMES_A"):
        return (
            f"Wrong direction: predicted '{pred_verdict}' but gold is '{gold}'. Re-check which "
            "mention's definition describes the broader/general category and which describes the "
            "more specific instance/subtype -- the subsumption direction was reversed."
        )
    if gold == "SAME_CONCEPT":
        return (
            f"Wrong: predicted '{pred_verdict}' but gold is SAME_CONCEPT. The two definitions "
            "describe the identical underlying concept (e.g. abbreviation vs full name, "
            "singular vs plural, or minor rephrasing) -- do not invent a general/specific "
            "distinction that the definitions don't actually support."
        )
    if pred_verdict == "SAME_CONCEPT":
        return (
            f"Wrong: predicted SAME_CONCEPT but gold is '{gold}'. The two definitions describe "
            "related but distinct concepts (one is broader/narrower than the other) -- they "
            "should not be merged as identical."
        )
    return f"Wrong: predicted '{pred_verdict}' but gold is '{gold}'."


def concept_alignment_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace=None,
    pred_name: Optional[str] = None,
    pred_trace=None,
    program_trace=None,
):
    gold_verdict = gold.gold_verdict
    pred_verdict = getattr(pred, "verdict", None)
    score = 1.0 if pred_verdict == gold_verdict else 0.0
    feedback = _feedback_for(gold_verdict, pred_verdict or "PARSE_FAILURE")
    return dspy.Prediction(score=score, feedback=feedback)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", default="light", choices=["light", "medium", "heavy"])
    parser.add_argument("--reflection-model", default=REFLECTION_MODEL)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--log-dir", default="logs/gepa_concept_alignment")
    args = parser.parse_args()

    settings = get_settings()
    task_lm = _build_lm(settings)
    dspy.settings.configure(lm=task_lm)
    print(f"task_lm = {task_lm.model}")

    reflection_lm = dspy.LM(model=args.reflection_model, temperature=1.0, cache=False)
    print(f"reflection_lm = {args.reflection_model}")

    trainset = load_examples(DATA_DIR / "concept_alignment_split_train.json")
    valset = load_examples(DATA_DIR / "concept_alignment_split_val.json")
    print(f"trainset={len(trainset)} valset={len(valset)}")

    student = ConceptDefinitionAndRelationModule()

    gepa = dspy.GEPA(
        metric=concept_alignment_metric,
        reflection_lm=reflection_lm,
        auto=args.auto,
        reflection_minibatch_size=3,
        seed=args.seed,
        track_stats=True,
        log_dir=args.log_dir,
    )

    optimized = gepa.compile(student=student, trainset=trainset, valset=valset)

    out_dir = Path("logs/gepa_concept_alignment_result")
    out_dir.mkdir(parents=True, exist_ok=True)
    optimized.save(str(out_dir / "optimized_program.json"))
    print(f"Saved optimized program to {out_dir / 'optimized_program.json'}")

    print("\n--- Optimized singleton_definer instructions ---")
    print(optimized.singleton_definer.signature.instructions)
    print("\n--- Optimized relational_definer instructions ---")
    print(optimized.relational_definer.signature.instructions)


if __name__ == "__main__":
    main()
