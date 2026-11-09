#!/usr/bin/env python3
"""Rationale ablation of the group planner (pre-registered in plan.md): does the planner's `rationale` change how many
of its groups are valid, and is it the order (reasoning before the answer) or only the extra text?

Conditions (`GROUP_PLAN_RATIONALE`): `none` no rationale, `before` the shipped prompt, `after` the same rationale
written after `unit_ids`. Only the planner prompt differs (`render_group_plan_prompt`). The extraction, outline and
concepts are the saved output of a VERA-Core run, so every call here is a planner call plus a writer call.

Steps, run from `backend/` in this order (only `run` calls paid APIs and it refuses without --confirm-paid):
    python scripts/rationale_ablation.py dry-run --phase dev            # prompt sizes and call counts, no LLM call
    python scripts/rationale_ablation.py run --phase dev --confirm-paid # targets x 3 conditions x 3 repeats -> JSONL
    python scripts/rationale_ablation.py sheet --phase dev --seed 1     # blind hand-read sheet + key (offline)
    python scripts/rationale_ablation.py score --phase dev --seed 1     # after the sheet is labelled (offline)
    python scripts/rationale_ablation.py analyze --phase dev            # automatic metrics (offline)

`run` skips keys already in the JSONL, so an interrupted run resumes; a call that failed is a recorded outcome and is
not retried (delete its line by hand if the failure was infrastructure, not the planner). Prompts and the scoring rule
are frozen before the test phase; no output of a run is used to change a prompt.
"""

from __future__ import annotations

import numpy  # noqa: F401  Must be imported before dspy to avoid lazy_import circular dependency

import argparse
import csv
import hashlib
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable, Optional

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from scipy.stats import beta

from app.config import Settings, get_settings
from app.evaluation.eval_compare import holm, paired_wilcoxon, report_metrics
from app.evaluation.integrity_checker import evaluate_structural_integrity
from app.llm import complete_text, dspy_context
from app.models import GROUP_PLAN_SINGLE, GroupPlanDraft, ResearchReport
from app.services.group_plan import (
    GENERAL_CONTEXT_HEADING,
    GROUP_WRITER_PROMPT,
    RATIONALE_MODES,
    _build_group_plan_prompt,
    _llm_group_planner,
    build_unit_cards,
    plan_group_items,
)
from app.services.pipeline import order_papers_in_section, write_group_plan_draft

CONDITIONS = RATIONALE_MODES  # ("before", "none", "after")
REPEATS = 3
SHEET_GROUPS = 60  # groups read per condition: an effort choice with no source (plan.md)
LABELS = ("valid", "over_attribution", "connective_only", "unsupported")
MARGIN = 0.10  # absolute difference in the invalid-group share that counts as importance: a heuristic with no source
BOOTSTRAPS = 5000
PHASE_DB = {"dev": "data/oarw/sample/vera-core.db", "test": "data/oarw/test/vera-core.db"}
OUT_DIR = BACKEND / "data" / "oarw" / "rationale_ablation"

PlannerFactory = Callable[[Settings, Callable[[str, str, float], None]], Callable[[str, list[dict]], GroupPlanDraft]]


# --- inputs --------------------------------------------------------------------------------------------------------


def load_reports(db_path: str, limit: Optional[int] = None) -> list[ResearchReport]:
    """The saved VERA-Core reports of one phase, in report-id order."""
    path = Path(db_path)
    if not path.is_absolute():
        path = BACKEND / path
    if not path.exists():
        raise FileNotFoundError(f"no saved reports at {path}; the test phase needs the VERA-Core extraction run first")
    rows = sqlite3.connect(path).execute("select payload from reports").fetchall()
    reports = sorted((ResearchReport.model_validate_json(row[0]) for row in rows), key=lambda report: report.id)
    return reports[:limit] if limit else reports


def call_key(report_id: str, condition: str, repeat: int) -> str:
    return f"{report_id}|{condition}|{repeat}"


def run_order(reports: list[ResearchReport], repeats: int, seed: int) -> list[tuple[ResearchReport, str, int]]:
    """Every (target, condition, repeat) once; the conditions of one repeat of one target come in a seeded random order."""
    order: list[tuple[ResearchReport, str, int]] = []
    for report in reports:
        for repeat in range(1, repeats + 1):
            conditions = list(CONDITIONS)
            random.Random(f"{seed}|{report.id}|{repeat}").shuffle(conditions)
            order.extend((report, condition, repeat) for condition in conditions)
    return order


# --- one call --------------------------------------------------------------------------------------------------------


def run_call(
    report: ResearchReport,
    condition: str,
    repeat: int,
    order: int,
    settings: Settings,
    planner_factory: Optional[PlannerFactory] = None,
    writer: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Plan and write one target under one condition. Every outcome, a failure included, comes back as a record."""
    run_settings = settings.model_copy(
        update={"group_plan_rationale": condition, "group_plan_cache_path": None, "writer_mode": "groups"}
    )
    calls: list[dict[str, Any]] = []

    def on_call(prompt: str, raw: str, seconds: float) -> None:
        calls.append(
            {"sha": hashlib.sha1(prompt.encode("utf-8")).hexdigest(), "prompt_chars": len(prompt), "raw": raw, "seconds": seconds}
        )

    base = (planner_factory or _llm_group_planner)(run_settings, on_call)
    drafts: list[GroupPlanDraft] = []

    def planner(question: str, cards: list[dict]) -> GroupPlanDraft:
        draft = base(question, cards)
        drafts.append(draft)
        return draft

    writer_log = {"chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def write(prompt: str) -> str:
        started = time.monotonic()
        answer = (writer or (lambda text: complete_text(run_settings, text)))(prompt)
        writer_log["chars_in"] += len(prompt)
        writer_log["chars_out"] += len(answer)
        writer_log["seconds"] += time.monotonic() - started
        return answer

    record: dict[str, Any] = {
        "key": call_key(report.id, condition, repeat),
        "report_id": report.id,
        "condition": condition,
        "repeat": repeat,
        "order": order,
        "error": None,
    }
    try:
        if report.outline is None:
            raise ValueError("the saved report has no outline")
        papers_by_id = {paper.id: paper for paper in report.papers}
        ranked = order_papers_in_section([paper.id for paper in report.papers], papers_by_id, report.units, report.concepts)
        rank = {paper_id: position for position, paper_id in enumerate(ranked)}
        items, cards, _, paper_of_number, plan_warnings = plan_group_items(
            report.question, report.papers, report.units, run_settings, run_settings.writer_sentences_per_paper,
            rank, planner, report.outline, report.concepts,
        )
        record.update(_plan_record(report, items, cards, paper_of_number, plan_warnings))
        final = drafts[-1]
        draft = write_group_plan_draft(
            report.question, report.outline, report.papers, report.units, report.concepts, report.synthesis.open_gaps,
            run_settings, planner=lambda question, cards_: final, writer=write,
        )
        full = report.model_copy(
            update={"related_work_markdown": draft.markdown, "writer_trace": draft.sentences, "writer_diagnostics": draft.diagnostics}
        )
        scores, parsed = evaluate_structural_integrity(full)
        record.update(
            {
                "citation_flags": draft.citation_flags,
                "diagnostics": {k: draft.diagnostics.get(k) for k in ("groups", "single_sentences", "group_flags", "group_members_omitted")},
                "metrics": {**report_metrics(full, parsed), "bc": scores.bibliography_coverage, "vcr": scores.valid_citation_ratio},
                "markdown": draft.markdown,
            }
        )
    except Exception as exc:  # a failed call is an outcome of the condition, recorded and counted, never hidden
        record["error"] = f"{type(exc).__name__}: {exc}"[:500]
    record.update(
        {
            "planner_calls": len(calls),
            "prompt_sha": calls[0]["sha"] if calls else None,
            "prompt_chars": calls[0]["prompt_chars"] if calls else None,
            "answer_chars": sum(len(call["raw"]) for call in calls),
            "planner_seconds": round(sum(call["seconds"] for call in calls), 3),
            "raw_answers": [call["raw"] for call in calls],
            "writer_chars_in": writer_log["chars_in"],
            "writer_chars_out": writer_log["chars_out"],
            "writer_seconds": round(writer_log["seconds"], 3),
        }
    )
    return record


def _plan_record(report: ResearchReport, items: list, cards: list[dict], paper_of_number: dict[int, str], warnings: list[str]) -> dict:
    """The repaired plan: each group with its members' chosen units (what the hand-read shows) and what code changed."""
    label_of = {paper.id: f"R{index}" for index, paper in enumerate(report.papers, start=1)}
    card_of = {card["label"]: card for card in cards}
    entry_of = {entry["id"]: entry for card in cards for entry in card["units"]}
    homes: dict[str, set[str]] = {}
    for section in report.outline.sections:
        for paper_id in section.paper_ids:
            homes.setdefault(paper_id, set()).add(section.name)
    groups = []
    for item in items:
        if item.kind == GROUP_PLAN_SINGLE:
            continue
        members = [
            {
                "label": label_of[paper_id],
                "title": card_of[label_of[paper_id]]["title"],
                "year": card_of[label_of[paper_id]].get("year"),
                "units": [entry_of[n] for n in item.unit_numbers if paper_of_number[n] == paper_id],
            }
            for paper_id in item.paper_ids
        ]
        shared = set.intersection(*(homes.get(paper_id, {GENERAL_CONTEXT_HEADING}) for paper_id in item.paper_ids))
        groups.append(
            {"item_id": item.item_id, "kind": item.kind, "point": item.point, "rationale": item.rationale,
             "members": members, "cross_section": not shared}
        )
    return {"groups": groups, "plan_warnings": warnings}


# --- run -----------------------------------------------------------------------------------------------------------


def out_path(phase: str) -> Path:
    return OUT_DIR / f"{phase}.jsonl"


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_phase(
    reports: list[ResearchReport],
    settings: Settings,
    path: Path,
    repeats: int = REPEATS,
    seed: int = 1,
    planner_factory: Optional[PlannerFactory] = None,
    writer: Optional[Callable[[str], str]] = None,
    phase: str = "dev",
) -> list[dict[str, Any]]:
    """Run every missing (target, condition, repeat), appending one JSON line per call. Returns the new records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {record["key"] for record in read_records(path)}
    new: list[dict[str, Any]] = []
    for position, (report, condition, repeat) in enumerate(run_order(reports, repeats, seed), start=1):
        if call_key(report.id, condition, repeat) in done:
            continue
        record = run_call(report, condition, repeat, position, settings, planner_factory, writer)
        record["phase"] = phase
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        new.append(record)
        status = "ERROR " + record["error"][:80] if record["error"] else f"{len(record.get('groups', []))} groups"
        print(f"[{position:03d}] {report.id[:8]} {condition:<6} #{repeat}: {status}")
    return new


def dry_run(reports: list[ResearchReport], settings: Settings, repeats: int = REPEATS) -> dict[str, Any]:
    """Prompt sizes and call counts per condition. Characters / 4 is only a rough token estimate (a heuristic)."""
    cap = settings.writer_sentences_per_paper
    chars = {condition: 0 for condition in CONDITIONS}
    cards_chars = 0
    for report in reports:
        cards, _, _ = build_unit_cards(report.papers, report.units, report.outline, report.concepts)
        cards_chars += len(json.dumps(cards, ensure_ascii=False))
        for condition in CONDITIONS:
            chars[condition] += len(_build_group_plan_prompt(report.question, cards, cap, condition))
    calls = len(reports) * repeats
    writer_chars = (len(GROUP_WRITER_PROMPT) + cards_chars // max(len(reports), 1)) * calls * len(CONDITIONS)  # upper bound
    return {
        "targets": len(reports),
        "calls_per_condition": calls,
        "planner_prompt_chars": {c: chars[c] * repeats for c in CONDITIONS},
        "planner_tokens_in_estimate": {c: chars[c] * repeats // 4 for c in CONDITIONS},
        "writer_tokens_in_upper_bound": writer_chars // 4,
    }


# --- blind hand-read ---------------------------------------------------------------------------------------------


def format_members(group: dict[str, Any]) -> str:
    lines = []
    for member in group["members"]:
        year = f" ({member['year']})" if member.get("year") else ""
        units = " || ".join(f"[{unit['id']}] {unit['text']}" for unit in member["units"])
        lines.append(f"{member['label']}{year} {member['title']} :: {units}")
    return "\n".join(lines)


def make_sheet(records: list[dict[str, Any]], seed: int, per_condition: int = SHEET_GROUPS) -> tuple[list[dict], list[dict]]:
    """Per condition `per_condition` groups of repeat 1, spread over the targets in turn; all conditions shuffled
    together. The sheet shows point, kind and the members' chosen units, never the condition or the rationale."""
    rng = random.Random(seed)
    picked: list[tuple[dict, dict]] = []
    for condition in CONDITIONS:
        by_target: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        for record in records:
            if record["condition"] == condition and record["repeat"] == 1 and not record["error"]:
                by_target[record["report_id"]].extend((record, group) for group in record.get("groups", []))
        targets = sorted(by_target)
        rng.shuffle(targets)
        for target in targets:
            rng.shuffle(by_target[target])
        chosen: list[tuple[dict, dict]] = []
        while len(chosen) < per_condition and any(by_target[t] for t in targets):
            for target in targets:
                if by_target[target] and len(chosen) < per_condition:
                    chosen.append(by_target[target].pop())
        if len(chosen) < per_condition:
            print(f"[WARN] condition {condition}: only {len(chosen)} groups available for the sheet")
        picked.extend(chosen)
    rng.shuffle(picked)
    sheet, key = [], []
    for row, (record, group) in enumerate(picked, start=1):
        sheet.append({"row": row, "point": group["point"], "kind": group["kind"], "members": format_members(group), "label": "", "note": ""})
        key.append({"row": row, "report_id": record["report_id"], "condition": record["condition"], "repeat": record["repeat"], "item_id": group["item_id"]})
    return sheet, key


def clopper_pearson(errors: int, n: int) -> tuple[float, float]:
    """Two-sided 95% interval of a proportion."""
    low = 0.0 if errors == 0 else float(beta.ppf(0.025, errors, n - errors + 1))
    high = 1.0 if errors == n else float(beta.ppf(0.975, errors + 1, n - errors))
    return low, high


def score_sheet(sheet: list[dict], key: list[dict], seed: int = 1, bootstraps: int = BOOTSTRAPS) -> dict[str, Any]:
    """Invalid-group share per condition with exact intervals, and the differences to `before` with a bootstrap interval
    that resamples whole targets (groups of one target are not independent)."""
    key_of = {int(row["row"]): row for row in key}
    problems = [r["row"] for r in sheet if r["label"] not in LABELS]
    if problems:
        raise ValueError(f"rows without a valid label ({', '.join(LABELS)}): {problems[:10]}")
    cells: dict[str, list[tuple[str, int]]] = defaultdict(list)  # condition -> (target, 1 if not valid)
    for row in sheet:
        info = key_of[int(row["row"])]
        cells[info["condition"]].append((info["report_id"], 0 if row["label"] == "valid" else 1))
    per_condition = {}
    for condition, values in cells.items():
        bad, n = sum(v for _, v in values), len(values)
        counts = {label: sum(1 for r in sheet if r["label"] == label and key_of[int(r["row"])]["condition"] == condition) for label in LABELS}
        per_condition[condition] = {"n": n, "not_valid": bad, "share": bad / n, "ci95": clopper_pearson(bad, n), "labels": counts}
    rng = random.Random(seed)
    targets = sorted({target for values in cells.values() for target, _ in values})
    differences = {}
    for condition in ("none", "after"):
        if condition not in cells or "before" not in cells:
            continue
        draws = []
        for _ in range(bootstraps):
            sample = [rng.choice(targets) for _ in targets]
            shares = []
            for name in (condition, "before"):
                picked = [v for target in sample for t, v in cells[name] if t == target]
                shares.append(sum(picked) / len(picked) if picked else None)
            if None not in shares:
                draws.append(shares[0] - shares[1])
        draws.sort()
        low, high = (draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]) if len(draws) > 1 else (None, None)
        differences[f"{condition}_minus_before"] = {
            "difference": per_condition[condition]["share"] - per_condition["before"]["share"], "ci95": (low, high), "resamples": len(draws)
        }
    return {"conditions": per_condition, "differences": differences, "margin": MARGIN, "seed": seed}


# --- automatic metrics -------------------------------------------------------------------------------------------


def pair_set(record: dict[str, Any]) -> frozenset:
    """The paper pairs that share a group in one plan."""
    pairs = set()
    for group in record.get("groups", []):
        pairs.update(frozenset(pair) for pair in combinations(sorted(m["label"] for m in group["members"]), 2))
    return frozenset(pairs)


def jaccard(a: frozenset, b: frozenset) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def stability(records: list[dict[str, Any]]) -> Optional[float]:
    """Mean pairwise Jaccard of the co-grouped paper pairs between the repeats of one (target, condition)."""
    sets = [pair_set(r) for r in records if not r["error"]]
    if len(sets) < 2:
        return None
    return mean(jaccard(a, b) for a, b in combinations(sets, 2))


def call_values(record: dict[str, Any]) -> dict[str, Optional[float]]:
    groups = record.get("groups", [])
    ok = not record["error"]
    plan_warnings = [w for w in record.get("plan_warnings", []) if w.startswith("Group plan:") and "proposed no group" not in w]
    metrics = record.get("metrics") or {}
    return {
        "failed": 0.0 if ok else 1.0,
        "empty_plan": (1.0 if ok and not groups else 0.0) if ok else None,
        "n_groups": float(len(groups)) if ok else None,
        "covered_papers": float(len({m["label"] for g in groups for m in g["members"]})) if ok else None,
        "warnings_per_group": (len(plan_warnings) / max(len(groups), 1)) if ok else None,
        "cross_section_share": (sum(g["cross_section"] for g in groups) / len(groups)) if ok and groups else None,
        "prompt_chars": float(record["prompt_chars"]) if record.get("prompt_chars") else None,
        "answer_chars": float(record["answer_chars"]),
        "planner_seconds": float(record["planner_seconds"]),
        **{name: metrics.get(name) for name in ("multi_paper_share", "citation_density", "leakage_rate", "bc", "words")},
    }


AUTOMATIC = ("failed", "empty_plan", "warnings_per_group", "n_groups", "covered_papers", "stability", "cross_section_share")
DESCRIPTIVE = ("multi_paper_share", "citation_density", "leakage_rate", "bc", "words", "answer_chars", "planner_seconds")


def analyze_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per condition and target the mean over repeats of each value; paired Wilcoxon of `before` against the other two
    conditions (two-sided, Holm over the two comparisons of a metric). The metrics are secondary and not corrected
    across metrics: read them as exploratory. A difference of `multi_paper_share` is not a benefit (plan.md)."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        grouped[(record["condition"], record["report_id"])].append(record)
    targets = sorted({report_id for _, report_id in grouped})
    table: dict[str, dict[str, dict[str, Optional[float]]]] = {c: {} for c in CONDITIONS}
    for condition in CONDITIONS:
        for target in targets:
            rows = grouped.get((condition, target), [])
            values: dict[str, Optional[float]] = {}
            per_call = [call_values(r) for r in rows]
            for name in (*AUTOMATIC, *DESCRIPTIVE):
                if name == "stability":
                    values[name] = stability(rows)
                else:
                    present = [v[name] for v in per_call if v.get(name) is not None]
                    values[name] = mean(present) if present else None
            table[condition][target] = values
    result: dict[str, Any] = {"targets": len(targets), "calls": len(records), "metrics": {}}
    for name in (*AUTOMATIC, *DESCRIPTIVE):
        row: dict[str, Any] = {"mean": {}, "p": {}}
        for condition in CONDITIONS:
            present = [v[name] for v in table[condition].values() if v[name] is not None]
            row["mean"][condition] = mean(present) if present else None
        p_values = {}
        for other in ("none", "after"):
            pairs = [(table["before"][t][name], table[other][t][name]) for t in targets]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            p = paired_wilcoxon([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
            if p is not None:
                p_values[f"before_vs_{other}"] = p
        row["p"] = holm(p_values) if p_values else {}
        result["metrics"][name] = row
    return result


# --- command line ----------------------------------------------------------------------------------------------------


def sheet_paths(phase: str, seed: int) -> tuple[Path, Path]:
    return OUT_DIR / f"{phase}_sheet_seed{seed}.csv", OUT_DIR / f"{phase}_sheet_seed{seed}_key.csv"


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dry-run", "run", "sheet", "score", "analyze"])
    parser.add_argument("--phase", choices=sorted(PHASE_DB), default="dev")
    parser.add_argument("--db", default=None, help="saved reports (default per phase)")
    parser.add_argument("--limit", type=int, default=None, help="first N targets only")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--confirm-paid", action="store_true", help="required by `run`: the author approved the paid calls")
    args = parser.parse_args()

    if args.command in ("dry-run", "run"):
        reports = load_reports(args.db or PHASE_DB[args.phase], args.limit)
        settings = get_settings()
        if args.command == "dry-run":
            print(json.dumps(dry_run(reports, settings, args.repeats), indent=2))
            return
        if not args.confirm_paid:
            sys.exit("run calls paid APIs; get the author's approval and pass --confirm-paid")
        with dspy_context(settings):
            run_phase(reports, settings, out_path(args.phase), args.repeats, args.seed, phase=args.phase)
        return
    records = read_records(out_path(args.phase))
    if args.command == "sheet":
        sheet, key = make_sheet(records, args.seed)
        sheet_path, key_path = sheet_paths(args.phase, args.seed)
        write_csv(sheet_path, sheet, ["row", "point", "kind", "members", "label", "note"])
        write_csv(key_path, key, ["row", "report_id", "condition", "repeat", "item_id"])
        print(f"{len(sheet)} groups to label ({'/'.join(LABELS)}) in {sheet_path}; the key stays in {key_path}")
    elif args.command == "score":
        sheet_path, key_path = sheet_paths(args.phase, args.seed)
        result = score_sheet(read_csv(sheet_path), read_csv(key_path), args.seed)
        (OUT_DIR / f"{args.phase}_score_seed{args.seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    else:
        result = analyze_records(records)
        (OUT_DIR / f"{args.phase}_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
