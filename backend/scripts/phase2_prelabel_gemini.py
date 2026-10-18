"""Phase 2b step 1: choose the pairs to label and let Gemini give a first opinion.

Three sets are produced (all with A/B positions randomly swapped, seeded):
  test   -- EVERY pair with similarity >= 0.85 in the three test runs (TEST_RUNS)
  audit  -- a random sample of pairs in the dropped band [0.75, 0.85) of those runs
            (tells us how much real relation the 0.85 blocking cut throws away)
  dev    -- candidates drawn from the other runs with similarity >= 0.85, excluding any
            pair that touches a paper retrieved for a test run (paper-level split)

The model sees only what the human annotator sees (mention text, entity type, source
sentence, paper title); the gpt-4.1-mini singleton definitions are withheld. Gemini is a
different model family from the generation model (judge-independence rule).

The prompt (instructions + 10 worked examples, with a span check) lives in phase2_concept_prompt.py.
One Gemini call per pair.

Modes (run from backend/):
  python scripts/phase2_prelabel_gemini.py                       choose candidates and label them (original flow)
  python scripts/phase2_prelabel_gemini.py --relabel-selected    label the ALREADY selected pairs again with the current
                                                                 prompt -> relabel_v2.json (--limit N writes relabel_v2_trial.json)
  python scripts/phase2_prelabel_gemini.py --apply-relabel       copy relabel_v2.json into gold_rest.csv (model columns only)
                                                                 and selected_*.json, after backing both up

Do NOT rerun phase2_sample_gold.py or phase2_export_csv.py after human labeling started: the first reselects
the pairs (it stratifies on the model label), the second overwrites the labeled CSVs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import litellm  # noqa: E402

from app.config import get_settings  # noqa: E402
from phase2_common import (  # noqa: E402
    AUDIT_LOW,
    LABELS,
    P3_THRESHOLD,
    PHASE2_DIR,
    SEED,
    TEST_RUNS,
    all_run_ids,
    backup_once,
    load_json,
    load_pool,
    maybe_swap,
    run_paper_ids,
    save_json,
)
from phase2_concept_prompt import build_messages, parse_result, validate_result  # noqa: E402

MODEL = "gemini/gemini-2.5-flash"
MAX_ATTEMPTS = 3
CONCURRENCY = 4
SELECTED_SETS = ("test", "audit", "dev")
MODEL_FIELDS = (
    "model_label",
    "model_parent",
    "model_rationale",
    "model_confidence",
    "model_span_a",
    "model_span_b",
    "model_soft_violations",
)


async def label_pair(pair: dict, api_key: str, semaphore: asyncio.Semaphore) -> dict | None:
    """One call for one pair. Returns {"result", "soft_violations"} or None after MAX_ATTEMPTS failures."""
    messages = build_messages(pair)
    async with semaphore:
        for _attempt in range(MAX_ATTEMPTS):
            try:
                response = await litellm.acompletion(
                    model=MODEL,
                    messages=messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    api_key=api_key,
                )
                result = parse_result(response.choices[0].message.content)
                hard, soft = validate_result(result, pair)
                if not hard:
                    return {"result": result, "soft_violations": soft}
                print(f"  retry {pair['pair_id']}: invalid answer: {hard}")
            except Exception as exc:  # noqa: BLE001 - report and retry
                print(f"  retry {pair['pair_id']} after:", type(exc).__name__, str(exc)[:120])
            await asyncio.sleep(2)
    return None


def model_fields(hit: dict | None) -> dict:
    """The model_* keys other scripts read (sample_gold, export_csv, import_csv), plus the span/confidence extras."""
    if hit is None:
        return dict.fromkeys(MODEL_FIELDS)
    result = hit["result"]
    return {
        "model_label": result["label"],
        "model_parent": result["parent"] if result["label"] == "PARENT_CHILD" else None,
        "model_rationale": result["reasoning"],
        "model_confidence": result["confidence"],
        "model_span_a": result["span_a"],
        "model_span_b": result["span_b"],
        "model_soft_violations": hit["soft_violations"],
    }


async def prelabel(pairs: list[dict], set_name: str, api_key: str) -> list[dict]:
    semaphore = asyncio.Semaphore(CONCURRENCY)
    hits = await asyncio.gather(*(label_pair(p, api_key, semaphore) for p in pairs))
    out = [{**pair, "set": set_name, **model_fields(hit)} for pair, hit in zip(pairs, hits)]
    missing = sum(1 for p in out if p["model_label"] is None)
    soft = sum(1 for p in out if p["model_soft_violations"])
    print(f"{set_name}: {len(out)} pairs labeled, {missing} without a model label, {soft} with prompt-rule violations")
    return out


def relabel_selected(api_key: str, limit: int | None, blind_only: bool = False) -> int:
    """Label the pairs already chosen for the human (A/B order kept as is). Returns the number of failed pairs."""
    pairs = [{**p, "set": name} for name in SELECTED_SETS for p in load_json(PHASE2_DIR / f"selected_{name}.json")]
    if blind_only:
        blind_ids = set(load_json(PHASE2_DIR / "csv_manifest.json")["blind_ids"])
        pairs = [p for p in pairs if p["pair_id"] in blind_ids]
    if limit:
        pairs = pairs[:limit]
    labeled = asyncio.run(prelabel(pairs, "selected", api_key))
    results = {p["pair_id"]: {"set": src["set"], **{k: p[k] for k in MODEL_FIELDS}} for src, p in zip(pairs, labeled)}
    failed = [pid for pid, row in results.items() if row["model_label"] is None]
    name = "relabel_v2_trial.json" if limit else "relabel_v2_blind.json" if blind_only else "relabel_v2.json"
    save_json(PHASE2_DIR / name, {pid: row for pid, row in results.items() if pid not in failed})
    print(f"wrote {name}: {len(results) - len(failed)} pairs")
    if failed:
        print(f"FAILED pairs ({len(failed)}): {failed}")
    return len(failed)


def apply_relabel() -> None:
    """Copy relabel_v2.json into selected_*.json and the model columns of gold_rest.csv (human columns untouched)."""
    relabel = load_json(PHASE2_DIR / "relabel_v2.json")
    selected = {name: load_json(PHASE2_DIR / f"selected_{name}.json") for name in SELECTED_SETS}
    csv_path = PHASE2_DIR / "gold_rest.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)

    wanted = {p["pair_id"] for pairs in selected.values() for p in pairs} | {r["pair_id"] for r in rows}
    missing = sorted(wanted - set(relabel))
    if missing:
        raise SystemExit(f"relabel_v2.json lacks {len(missing)} selected pairs (rerun --relabel-selected): {missing[:5]}...")

    # Everything is validated; only now back up and write.
    backup_once([f"selected_{name}.json" for name in SELECTED_SETS], label="_before_prompt_v2")
    csv_backup = PHASE2_DIR / "gold_rest.v1_model_labels.csv"
    if not csv_backup.exists():
        csv_backup.write_bytes(csv_path.read_bytes())

    for name, pairs in selected.items():
        for pair in pairs:
            pair.update({k: relabel[pair["pair_id"]][k] for k in MODEL_FIELDS})
        save_json(PHASE2_DIR / f"selected_{name}.json", pairs)
    for row in rows:
        new = relabel[row["pair_id"]]
        row["model_label"] = new["model_label"]
        row["model_parent"] = new["model_parent"] or ""
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"applied: {sum(len(p) for p in selected.values())} selected pairs, {len(rows)} gold_rest rows (model columns only)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-candidates", type=int, default=300)
    parser.add_argument("--audit", type=int, default=30)
    parser.add_argument("--relabel-selected", action="store_true", help="label the already selected pairs again")
    parser.add_argument("--limit", type=int, help="with --relabel-selected: only the first N pairs (trial)")
    parser.add_argument("--blind-only", action="store_true", help="with --relabel-selected: only the 43 blind pairs -> relabel_v2_blind.json")
    parser.add_argument("--apply-relabel", action="store_true", help="copy relabel_v2.json into gold_rest.csv / selected_*.json")
    args = parser.parse_args()

    if args.apply_relabel:
        apply_relabel()
        return

    settings = get_settings()
    api_key = settings.gemini_api_key
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set")
    if args.relabel_selected:
        raise SystemExit(1 if relabel_selected(api_key, args.limit, args.blind_only) else 0)
    rng = random.Random(SEED)

    test_pairs, band_pairs = [], []
    for run_id in TEST_RUNS:
        for pair in load_pool(run_id)["pairs"]:
            (test_pairs if pair["similarity"] >= P3_THRESHOLD else band_pairs).append(pair)
    audit_pairs = rng.sample(band_pairs, min(args.audit, len(band_pairs)))

    test_papers = set().union(*(run_paper_ids(r) for r in TEST_RUNS))
    dev_pool = []
    for run_id in all_run_ids():
        if run_id in TEST_RUNS:
            continue
        for pair in load_pool(run_id)["pairs"]:
            if pair["similarity"] < P3_THRESHOLD:
                continue
            papers = set(pair["mention_a"]["paper_ids"]) | set(pair["mention_b"]["paper_ids"])
            if papers & test_papers:
                continue
            dev_pool.append(pair)

    by_type = {t: [p for p in dev_pool if p["mention_a"]["entity_type"] == t] for t in ("Metric", "Task", "Method")}
    dev_candidates = rng.sample(by_type["Metric"], min(60, len(by_type["Metric"])))
    dev_candidates += rng.sample(by_type["Task"], min(100, len(by_type["Task"])))
    dev_candidates += rng.sample(by_type["Method"], min(max(args.dev_candidates - len(dev_candidates), 0), len(by_type["Method"])))
    print(
        f"test={len(test_pairs)} audit={len(audit_pairs)} dev_pool={len(dev_pool)} dev_candidates={len(dev_candidates)} "
        f"(excluded {len(test_papers)} test papers)"
    )

    async def run_all():
        return (
            await prelabel([maybe_swap(p) for p in test_pairs], "test", api_key),
            await prelabel([maybe_swap(p) for p in audit_pairs], "audit", api_key),
            await prelabel([maybe_swap(p) for p in dev_candidates], "dev", api_key),
        )

    test, audit, dev = asyncio.run(run_all())
    save_json(PHASE2_DIR / "prelabel_test.json", test)
    save_json(PHASE2_DIR / "prelabel_audit.json", audit)
    save_json(PHASE2_DIR / "prelabel_dev_candidates.json", dev)

    for name, rows in (("test", test), ("audit", audit), ("dev candidates", dev)):
        counts = {label: sum(1 for p in rows if p["model_label"] == label) for label in LABELS}
        print(f"Gemini label distribution - {name}: {counts}")


if __name__ == "__main__":
    main()
