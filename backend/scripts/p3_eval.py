"""Score the P3 edge step against the hand-labelled pair sample (`scripts/sample_pairs.py`).

P3 runs on the saved P2 clusters of the reports in `--db` (`edge_planner`, one call per cluster, answers cached by
model + prompt version + prompt in `--cache`). The validated edge of a sample pair is its predicted label; a pair with no
edge is `neutral`. Without `--run` the script only plans: it counts the clusters, the calls the cache does not answer and
the prompt size, and calls no model (the dry run writes to a temporary copy of the cache). `--run` makes the paid calls:
approval first, and the prompt must be frozen.

    PYTHONPATH=. python scripts/p3_eval.py --db data/oarw/test/lean-edge-r1.db --sheet data/oarw/test/pair_sample/sheet.csv \
        --key data/oarw/test/pair_sample/key.csv
    PYTHONPATH=. python scripts/p3_eval.py ... --run --out results_a.json
    PYTHONPATH=. python scripts/p3_eval.py --compare results_a.json results_b.json
    PYTHONPATH=. python scripts/p3_eval.py ... --export-rare data/oarw/test/rare_pairs

`--export-rare DIR` (after `--run`, 0 model calls) builds a blind sheet of every pair that P3 labelled `conflict`,
`builds_on` or `support` on every cluster of the reports, in the format of `sample_pairs.py` (same labelling rules; pairs
that touch the prompt-example topics are left out). The sheet shows no P3 output; the key file holds the predicted
label in its `stratum` column. It stops when the cache does not answer every cluster, so run `--run` first. The labelled
rows give the precision of each rare label (pooled sampling: the pool is what P3 predicted, so recall stays unmeasured).

Metrics (all on the labelled pairs): accuracy with a Wilson 95% interval against the baselines "always the commonest gold
label", "always alternative" and "always neutral"; the confusion matrix (gold rows, predicted columns); precision and
recall per label with their counts (a label with fewer than 5 gold pairs is not interpretable); the same on "related or
not" (any edge against `neutral`); the direction of `builds_on` hits; and whether the predicted evidence
sentences equal the sentences the author marked. The predicted label shares over every pair inside the clusters are
printed too (the share of `alternative` shows whether it becomes a dump). `--compare` pairs two result files by row:
accuracy of each, rows only one gets right and a two-sided sign test.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings
from app.models import EdgesDraft, ResearchReport
from app.services.edge_plan import EDGE_PROMPT_VERSION, _llm_extractor, edge_planner
from app.services.group_plan import build_unit_cards
from app.store import SQLiteReportStore
from scripts.sample_pairs import EXCLUDE_KEYWORDS, section_pairs, touches_excluded, write_sheets

LABELS = ("conflict", "builds_on", "support", "alternative", "neutral")
RARE = ("conflict", "builds_on", "support")  # the labels the 45-pair sample cannot measure
NEUTRAL = "neutral"
MIN_GOLD_FOR_RATES = 5  # a label with fewer gold pairs is shown but marked not interpretable (author's heuristic)


def wilson(successes: int, total: int, z: float = 1.96) -> Optional[list[float]]:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _int_or_none(text: str) -> Optional[int]:
    text = (text or "").strip()
    return int(text) if text.isdigit() else None


def read_rows(sheet_path: Path, key_path: Path) -> list[dict]:
    """The labelled rows of the sheet joined with their key row; raises on a missing or unknown label."""
    with open(sheet_path, encoding="utf-8-sig", newline="") as handle:
        sheet = {row["row"]: row for row in csv.DictReader(handle)}
    with open(key_path, encoding="utf-8", newline="") as handle:
        key = {row["row"]: row for row in csv.DictReader(handle)}
    rows = []
    for number, sheet_row in sheet.items():
        label = sheet_row["label"].strip().lower()
        if label not in LABELS:
            raise ValueError(f"row {number}: label '{sheet_row['label']}' is not one of {LABELS}")
        k = key[number]
        rows.append(
            {
                "row": int(number),
                "gold": label,
                "later": sheet_row["later"].strip().upper(),
                "gold_a_sentence": _int_or_none(sheet_row["a_sentence"]),
                "gold_b_sentence": _int_or_none(sheet_row["b_sentence"]),
                "report_id": k["report_id"],
                "section": k["section"],
                "paper_a_id": k["paper_a_id"],
                "paper_b_id": k["paper_b_id"],
            }
        )
    return sorted(rows, key=lambda row: row["row"])


def unit_positions(report: ResearchReport, int_map: dict[str, str], paper_of_number: dict[int, str]) -> dict[int, tuple[str, int]]:
    """Unit number of this run's cards -> (paper id, position 1..k of the sentence in the paper, as on the sheet)."""
    sentence_of = {unit.unit_id: unit.sentence_id for unit in report.units}
    order: dict[str, list[int]] = {}
    for unit in report.units:
        order.setdefault(unit.paper_id, []).append(unit.sentence_id)
    result: dict[int, tuple[str, int]] = {}
    for number, paper_id in paper_of_number.items():
        sentence_id = sentence_of[int_map[str(number)]]
        result[number] = (paper_id, sorted(order[paper_id]).index(sentence_id) + 1)
    return result


def run_planner(
    reports: list[ResearchReport],
    cache_path: Optional[str],
    run: bool,
    extractor: Optional[Callable[[str], EdgesDraft]] = None,
) -> tuple[dict[str, dict[frozenset, dict]], dict[str, dict[int, tuple[str, int]]], dict]:
    """P3 over every cluster of every report. Returns the validated edges by report and paper pair, the unit positions by
    report and the call statistics. Without `run` the calls are counted and answered with an empty edge list, and the
    cache is a temporary copy, so nothing is asked and nothing is stored."""
    stats = {"clusters": 0, "calls": 0, "cached": 0, "prompt_chars": 0}
    settings = Settings()
    temporary = tempfile.TemporaryDirectory()
    cache = cache_path
    if not run:
        cache = str(Path(temporary.name) / "edge_plans.json")
        if cache_path and Path(cache_path).exists():
            shutil.copy(cache_path, cache)
    base = extractor or (_llm_extractor(settings) if run else (lambda _prompt: EdgesDraft(edges=[])))

    def counting(prompt: str) -> EdgesDraft:
        stats["calls"] += 1
        stats["prompt_chars"] += len(prompt)
        return base(prompt)

    predictions: dict[str, dict[frozenset, dict]] = {}
    positions: dict[str, dict[int, tuple[str, int]]] = {}
    for report in reports:
        if report.outline is None:
            continue
        cards, int_map, paper_of_number = build_unit_cards(report.papers, report.units, report.outline)
        if len(cards) < 2:
            continue
        log: list[dict] = []
        planner = edge_planner(report.papers, report.outline, settings, extractor=counting, cache_path=cache, log=log)
        planner(report.question, cards)
        positions[report.id] = unit_positions(report, int_map, paper_of_number)
        found: dict[frozenset, dict] = {}
        for record in log:
            if record["section"] is None:
                continue
            stats["clusters"] += 1
            for pair in record["pairs"]:
                found[frozenset((pair["a_paper_id"], pair["b_paper_id"]))] = pair
        predictions[report.id] = found
    stats["cached"] = stats["clusters"] - stats["calls"]
    temporary.cleanup()
    return predictions, positions, stats


def predict_rows(rows: list[dict], predictions: dict[str, dict[frozenset, dict]], positions: dict[str, dict]) -> list[dict]:
    """Each row with its predicted label, the direction and evidence checks."""
    out = []
    for row in rows:
        edge = predictions.get(row["report_id"], {}).get(frozenset((row["paper_a_id"], row["paper_b_id"])))
        entry = dict(row, pred=edge["relation"] if edge else NEUTRAL)
        if edge:
            if edge["relation"] == "builds_on":
                entry["pred_later"] = "A" if edge["a_paper_id"] == row["paper_a_id"] else "B"
            # cached logs written before an edge carried several units hold one `a_unit` / `b_unit`
            numbers = [n for end in ("a", "b") for n in (edge.get(f"{end}_units") or [edge.get(f"{end}_unit")]) if n is not None]
            if numbers:
                located = positions[row["report_id"]]
                sentences: dict[str, list] = {}
                for number in numbers:
                    paper_id, sentence_id = located[number]
                    sentences.setdefault(paper_id, []).append(sentence_id)
                # the sentences the edge cites for each paper of the pair (one or several)
                entry["pred_a_sentence"] = sentences.get(row["paper_a_id"])
                entry["pred_b_sentence"] = sentences.get(row["paper_b_id"])
        out.append(entry)
    return out


def metrics(scored: list[dict]) -> dict:
    n = len(scored)
    gold_counts = Counter(row["gold"] for row in scored)
    correct = sum(row["gold"] == row["pred"] for row in scored)
    confusion = {g: {p: sum(1 for r in scored if r["gold"] == g and r["pred"] == p) for p in LABELS} for g in LABELS}
    per_label = {}
    for label in LABELS:
        tp = confusion[label][label]
        predicted = sum(confusion[g][label] for g in LABELS)
        gold = gold_counts[label]
        per_label[label] = {
            "gold": gold,
            "predicted": predicted,
            "tp": tp,
            "precision": round(tp / predicted, 4) if predicted else None,
            "recall": round(tp / gold, 4) if gold else None,
            "interpretable": gold >= MIN_GOLD_FOR_RATES,
        }
    related_gold = [row["gold"] != NEUTRAL for row in scored]
    related_pred = [row["pred"] != NEUTRAL for row in scored]
    related_correct = sum(g == p for g, p in zip(related_gold, related_pred))
    hits = [row for row in scored if row["gold"] == "builds_on" and row["pred"] == "builds_on"]
    evidence_rows = [
        row for row in scored
        if row["gold"] == row["pred"] != NEUTRAL and row.get("pred_a_sentence") is not None
        and row["gold_a_sentence"] is not None and row["gold_b_sentence"] is not None
    ]
    return {
        "n": n,
        "accuracy": {"value": round(correct / n, 4), "correct": correct, "ci95": wilson(correct, n)},
        "baselines": {
            "commonest_gold_label": round(max(gold_counts.values()) / n, 4),
            "always_alternative": round(gold_counts["alternative"] / n, 4),
            "always_neutral": round(gold_counts[NEUTRAL] / n, 4),
        },
        "gold_counts": dict(gold_counts),
        "predicted_counts": dict(Counter(row["pred"] for row in scored)),
        "confusion": confusion,
        "per_label": per_label,
        "related_or_not": {"accuracy": round(related_correct / n, 4), "correct": related_correct, "ci95": wilson(related_correct, n)},
        "builds_on_direction": {"hits": len(hits), "right": sum(1 for r in hits if r["later"] and r.get("pred_later") == r["later"])},
        "evidence": {
            "rows": len(evidence_rows),
            # a gold sentence counts as found when it is among the sentences the edge cites for that paper
            "both_sentences_equal": sum(
                r["gold_a_sentence"] in (r["pred_a_sentence"] or []) and r["gold_b_sentence"] in (r["pred_b_sentence"] or []) for r in evidence_rows
            ),
            "one_sentence_equal": sum(
                r["gold_a_sentence"] in (r["pred_a_sentence"] or []) or r["gold_b_sentence"] in (r["pred_b_sentence"] or []) for r in evidence_rows
            ),
        },
    }


def pool_shares(reports: list[ResearchReport], predictions: dict[str, dict[frozenset, dict]]) -> dict:
    """Predicted label of every pair inside the clusters (not only the sampled ones)."""
    counts: Counter = Counter()
    for report in reports:
        found = predictions.get(report.id, {})
        for _, a_id, b_id in section_pairs(report):
            edge = found.get(frozenset((a_id, b_id)))
            counts[edge["relation"] if edge else NEUTRAL] += 1
    total = sum(counts.values())
    return {"pairs": total, "counts": dict(counts), "shares": {k: round(v / total, 4) for k, v in counts.items()} if total else {}}


def rare_rows(reports: list[ResearchReport], predictions: dict[str, dict[frozenset, dict]]) -> list[dict]:
    """Rows for `sample_pairs.write_sheets`: every pair P3 labelled with a rare relation, minus the pairs that touch a
    prompt-example topic. The predicted relation goes to the key's `stratum` column, never to the sheet."""
    rows: list[dict] = []
    for report in reports:
        papers = {paper.id: paper for paper in report.papers}
        label_of = {ref.paper_id: ref.label for ref in report.references}
        section_of = {frozenset((a, b)): name for name, a, b in section_pairs(report)}
        for pair, edge in sorted(predictions.get(report.id, {}).items(), key=lambda item: (item[1]["a_paper_id"], item[1]["b_paper_id"])):
            a_id, b_id = edge["a_paper_id"], edge["b_paper_id"]
            if edge["relation"] not in RARE or pair not in section_of or a_id not in papers or b_id not in papers:
                continue
            if touches_excluded(papers[a_id], EXCLUDE_KEYWORDS) or touches_excluded(papers[b_id], EXCLUDE_KEYWORDS):
                continue
            rows.append(
                {
                    "report_id": report.id,
                    "question": report.question[:80].replace("\n", " "),
                    "section": section_of[pair],
                    "paper_a_id": a_id,
                    "paper_b_id": b_id,
                    "label_a": label_of.get(a_id, ""),
                    "label_b": label_of.get(b_id, ""),
                    "stratum": edge["relation"],
                    "cosine": 0.0,
                }
            )
    return rows


def sign_test(only_a: int, only_b: int) -> float:
    """Two-sided exact sign test on the rows only one file gets right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def compare(first: dict, second: dict) -> dict:
    a_rows = {row["row"]: row for row in first["rows"]}
    b_rows = {row["row"]: row for row in second["rows"]}
    shared = sorted(set(a_rows) & set(b_rows))
    a_right = {n for n in shared if a_rows[n]["gold"] == a_rows[n]["pred"]}
    b_right = {n for n in shared if b_rows[n]["gold"] == b_rows[n]["pred"]}
    only_a, only_b = len(a_right - b_right), len(b_right - a_right)
    return {
        "rows": len(shared),
        "accuracy_a": round(len(a_right) / len(shared), 4) if shared else None,
        "accuracy_b": round(len(b_right) / len(shared), 4) if shared else None,
        "only_a_right": only_a,
        "only_b_right": only_b,
        "both_right": len(a_right & b_right),
        "both_wrong": len(shared) - len(a_right | b_right),
        "sign_test_p": sign_test(only_a, only_b),
        "label_changed": sum(a_rows[n]["pred"] != b_rows[n]["pred"] for n in shared),
        "prompt_version_a": first["meta"].get("prompt_version"),
        "prompt_version_b": second["meta"].get("prompt_version"),
    }


def _print_metrics(result: dict) -> None:
    accuracy = result["accuracy"]
    print(f"accuracy {accuracy['correct']}/{result['n']} = {accuracy['value']:.3f}, 95% CI {accuracy['ci95']}")
    print("baselines (to beat):", result["baselines"])
    print("gold:", result["gold_counts"], "| predicted:", result["predicted_counts"])
    print("confusion (gold rows, predicted columns):")
    print("  " + " ".join(f"{label[:6]:>7}" for label in LABELS))
    for gold in LABELS:
        print(f"  {gold[:6]:<7}" + " ".join(f"{result['confusion'][gold][pred]:>6}" for pred in LABELS))
    for label, entry in result["per_label"].items():
        note = "" if entry["interpretable"] else "  (fewer than 5 gold pairs: not interpretable)"
        print(f"  {label}: precision {entry['precision']} recall {entry['recall']} (tp {entry['tp']}, predicted {entry['predicted']}, gold {entry['gold']}){note}")
    print("related or not:", result["related_or_not"])
    print("builds_on direction:", result["builds_on_direction"], "| evidence:", result["evidence"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", help="saved reports with a P2 outline")
    parser.add_argument("--sheet")
    parser.add_argument("--key")
    parser.add_argument("--cache", default=Settings().edge_plan_cache_path)
    parser.add_argument("--run", action="store_true", help="make the paid calls (approval first, prompt frozen)")
    parser.add_argument("--out")
    parser.add_argument("--export-rare", metavar="DIR", help="blind sheet of the pairs P3 labelled conflict, builds_on or support")
    parser.add_argument("--seed", type=int, default=1, help="row order and A/B order of the exported sheet")
    parser.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = parser.parse_args()

    if args.compare:
        result = compare(*(json.loads(Path(path).read_text(encoding="utf-8")) for path in args.compare))
        print(json.dumps(result, indent=2))
        return
    if not (args.db and args.sheet and args.key):
        parser.error("--db, --sheet and --key are required")

    if args.export_rare and args.run:
        parser.error("--export-rare reads the cache only: run --run first, then export in a second command")
    store = SQLiteReportStore(args.db)
    reports = [store.get(summary.id) for summary in sorted(store.list_reports(1000), key=lambda s: s.question)]
    reports = [report for report in reports if report is not None]
    rows = read_rows(Path(args.sheet), Path(args.key))
    predictions, positions, stats = run_planner(reports, args.cache, args.run)
    if args.export_rare:
        if stats["calls"]:
            raise SystemExit(f"the cache does not answer {stats['calls']} of {stats['clusters']} clusters: run with --run first (without --export-rare)")
        pooled = rare_rows(reports, predictions)
        write_sheets(pooled, {report.id: report for report in reports}, Path(args.export_rare), random.Random(args.seed))
        print(f"wrote {len(pooled)} rare-label pairs to {args.export_rare}:", dict(Counter(row["stratum"] for row in pooled)))
        return
    print(f"prompt {EDGE_PROMPT_VERSION}: {stats['clusters']} clusters, {stats['calls']} calls "
          f"{'made' if args.run else 'needed (not made)'}, {stats['cached']} answered by the cache, prompt {stats['prompt_chars']} chars")
    if not args.run:
        print("plan only: no model was called; add --run (after approval) to score")
        return
    scored = predict_rows(rows, predictions, positions)
    result = metrics(scored)
    _print_metrics(result)
    pool = pool_shares(reports, predictions)
    print("predicted labels over every pair inside the clusters:", pool["counts"], pool["shares"])
    if args.out:
        settings = Settings()
        meta = {"prompt_version": EDGE_PROMPT_VERSION,
                "model": settings.group_plan_model or settings.llm_model, **stats}
        Path(args.out).write_text(
            json.dumps({"meta": meta, "metrics": result, "pool": pool, "rows": scored}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
