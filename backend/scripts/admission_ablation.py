"""Ablation of the `reason` key of the mention-admission judge (pre-registered in plan.md as DEC-EVAL-23).

Question: does the judge's short `reason` (written before the verdict) change the verdicts' agreement with the
hand-labelled Q04 gold sheet? Only the answer schema differs (`render_admission_prompt`); the input is the saved Q04 run
(`data/bench_vera-core_q04_new_prompts.db`: units with the `P2` mentions), so a run is the judge call(s) of one condition.

    python scripts/admission_ablation.py dry-run                 # prompt sizes and call counts, no LLM call
    python scripts/admission_ablation.py --confirm-paid run      # conditions x repeats -> JSONL (paid)
    python scripts/admission_ablation.py analyze                 # score every run against the gold sheet (offline)

Run from `backend/`. `run` skips (condition, repeat) pairs already in the JSONL; a failed batch is recorded in the run's
warnings, not hidden. The judge is not exactly repeatable at temperature 0 (evidence.md 2.9), hence the repeats.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))

from app.config import Settings  # noqa: E402
from app.llm import complete_text  # noqa: E402
from app.services.mention_admission import (  # noqa: E402
    ADMISSION_BATCH_SIZE,
    _collect,
    _prompt,
    admit_mentions,
    term_key,
)
import p2_gold_score  # noqa: E402

CONDITIONS = ("with_reason", "no_reason")
DB = "data/bench_vera-core_q04_new_prompts.db"
GOLD = ("app/evaluation/data/handread/p2_gold_q04.csv", "app/evaluation/data/handread/p2_gold_q04_extra.csv")
OUT = "data/admission_ablation/q04.jsonl"
VERDICT_PRED = {"TASK": "KEEP_TASK", "METHOD": "KEEP_METHOD", "FAMILY": "FAMILY", "REJECT": "REJECT"}
METRICS = ("admitted", "precision_admitted", "junk_admitted_rate", "lost_concept_rate", "wrong_type_rate", "family_precision", "family_recall")


def load_input(db: str):
    sys.path.insert(0, str(BACKEND))
    from rationale_ablation import load_reports

    report = load_reports(db, limit=1)[0]
    return report.question, report.units


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_order(repeats: int, seed: int) -> list[tuple[str, int]]:
    """Repeat by repeat, the two conditions in a seeded random order inside each repeat."""
    order: list[tuple[str, int]] = []
    rng = random.Random(seed)
    for repeat in range(1, repeats + 1):
        pair = list(CONDITIONS)
        rng.shuffle(pair)
        order.extend((condition, repeat) for condition in pair)
    return order


def run_one(question: str, units, settings: Settings, condition: str, repeat: int, llm=None) -> dict:
    call_settings = settings.model_copy(update={"mentions_admission_reason": condition == "with_reason"})
    raw: list[str] = []
    mentions_model = call_settings.mentions_admission_model or call_settings.mentions_model or call_settings.llm_model
    answering = call_settings.model_copy(update={"llm_model": mentions_model, "llm_temperature": 0.0})

    def call(prompt: str) -> str:
        answer = llm(prompt) if llm is not None else complete_text(answering, prompt)
        raw.append(answer)
        return answer

    started = time.time()
    result = admit_mentions(units, question, call_settings, llm=call)
    return {
        "condition": condition,
        "repeat": repeat,
        "seconds": round(time.time() - started, 2),
        "decisions": result.decisions,
        "diagnostics": result.diagnostics,
        "warnings": result.warnings,
        "raw_answers": raw,
    }


def run_phase(question: str, units, settings: Settings, path: Path, repeats: int, seed: int, llm=None) -> list[dict]:
    done = {(r["condition"], r["repeat"]) for r in read_records(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    new: list[dict] = []
    for condition, repeat in run_order(repeats, seed):
        if (condition, repeat) in done:
            continue
        record = run_one(question, units, settings, condition, repeat, llm)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        new.append(record)
    return new


def predictions(units, decisions: dict[str, str]) -> list[dict]:
    """One entry per distinct (paper, string, first-pass type) Task/Method mention, in the format of p2_gold_score."""
    seen: dict[tuple, dict] = {}
    for unit in units:
        for mention in unit.mentions:
            if mention.entity_type not in ("Task", "Method"):
                continue
            key = (unit.paper_id, term_key(mention.text), mention.entity_type)
            verdict = decisions.get(f"{mention.entity_type}|{term_key(mention.text)}")
            seen.setdefault(
                key,
                {
                    "paper_id": unit.paper_id,
                    "string": mention.text,
                    "p2_type": mention.entity_type,
                    "verdict": VERDICT_PRED[verdict] if verdict else f"KEEP_{mention.entity_type.upper()}",
                },
            )
    return list(seen.values())


def analyze_records(units, records: list[dict], gold: list[dict]) -> dict:
    by_condition: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    for record in sorted(records, key=lambda r: (r["condition"], r["repeat"])):
        scored = p2_gold_score.score(gold, predictions(units, record["decisions"]))
        by_condition[record["condition"]].append({"repeat": record["repeat"], "scores": scored, "record": record})

    def mean(values: list) -> float | None:
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    summary: dict = {"runs": {c: len(v) for c, v in by_condition.items()}, "metrics": {}, "stability": {}, "failed_batches": {}}
    for metric in METRICS:
        summary["metrics"][metric] = {
            c: {"mean": mean([r["scores"][metric] for r in runs]), "per_run": [r["scores"][metric] for r in runs]}
            for c, runs in by_condition.items()
        }
    for condition, runs in by_condition.items():
        terms = Counter()
        keys = set().union(*[set(r["record"]["decisions"]) for r in runs]) if runs else set()
        for key in keys:
            verdicts = {r["record"]["decisions"].get(key) for r in runs}
            terms["same" if len(verdicts) == 1 else "different"] += 1
        summary["stability"][condition] = {"terms_with_identical_verdict": terms["same"], "terms_with_different_verdict": terms["different"]}
        summary["failed_batches"][condition] = sum(r["record"]["diagnostics"].get("failed_batches", 0) for r in runs)
    both = {c: runs[0]["record"]["decisions"] for c, runs in by_condition.items() if runs}
    if len(both) == 2:
        keys = set(both["with_reason"]) & set(both["no_reason"])
        summary["agreement_between_conditions_repeat1"] = {
            "terms": len(keys),
            "identical_verdict": sum(both["with_reason"][k] == both["no_reason"][k] for k in keys),
        }
    return summary


def dry_run(question: str, units, repeats: int) -> dict:
    candidates = _collect(units)
    batch = candidates[:ADMISSION_BATCH_SIZE]
    return {
        "candidates": len(candidates),
        "calls_per_run": -(-len(candidates) // ADMISSION_BATCH_SIZE),
        "runs": len(CONDITIONS) * repeats,
        "llm_calls": len(CONDITIONS) * repeats * -(-len(candidates) // ADMISSION_BATCH_SIZE),
        "first_batch_prompt_chars": {
            "with_reason": len(_prompt(question, batch, True)),
            "no_reason": len(_prompt(question, batch, False)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dry-run", "run", "analyze"])
    parser.add_argument("--db", default=DB)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--confirm-paid", action="store_true")
    args = parser.parse_args()

    question, units = load_input(str(BACKEND / args.db))
    out = BACKEND / OUT
    if args.command == "dry-run":
        print(json.dumps(dry_run(question, units, args.repeats), indent=2))
    elif args.command == "run":
        if not args.confirm_paid:
            raise SystemExit("`run` calls the paid LLM API: pass --confirm-paid once the author has approved the prompt and the run.")
        new = run_phase(question, units, Settings(), out, args.repeats, args.seed)
        for record in new:
            print(f"{record['condition']} #{record['repeat']}: {record['diagnostics']['terms_by_verdict']} failed_batches={record['diagnostics']['failed_batches']}")
    else:
        gold = []
        for path in GOLD:
            gold += p2_gold_score.load_gold(str(BACKEND / path))
        print(json.dumps(analyze_records(units, read_records(out), gold), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
