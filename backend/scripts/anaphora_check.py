"""Dangling-reference check of the evidence of the edges and of the written sentences (DEC-ARCH-38; reads saved reports, 0 LLM calls).

Question: does an edge end of 1 to 4 original sentences (`P3 5l-e`) reach the writer with fewer evidence sentences that open
with a word that points back ("This", "These", "It", ...) and whose preceding abstract sentence is not in the same set, than
the one-sentence end of `P3 5l-a`? The rule is fixed here, before any run, and is a heuristic with no source:

- an opener is a sentence whose first word is in `POINTING`; pointing words are the demonstratives and the personal pronouns
  that refer to an earlier sentence. Connectives ("However", "Thus") are counted apart in `CONNECTIVES` because they need the
  earlier sentence for the logic, not for the referent;
- a sentence is dangling when it is an opener and the sentence with the previous number of the same paper is not in the set
  that the edge end (or the written sentence) carries; the first sentence of an abstract has no previous one and is never dangling;
- the unit of count is the edge end (an end is dangling when any of its sentences is) and the written sentence (dangling when
  any traced sentence of its units is).

The check says nothing about whether the sentence is understood without its neighbour: a pronoun can refer to something named
in the same sentence. It counts a risk, and the result is read beside the hand-read, never instead of it.

    PYTHONPATH=. python scripts/anaphora_check.py --arm vera-v9-r2=data/oarw/test_50/vera-v9-r2.db --arm vera-5le-r1=data/oarw/test_50/vera-5le-r1.db
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics

POINTING = ("this", "these", "those", "such", "that", "it", "they", "their", "its", "them", "he", "she")
CONNECTIVES = ("however", "thus", "therefore", "moreover", "furthermore", "additionally", "hence", "consequently", "also")
_FIRST_WORD = re.compile(r"[A-Za-z']+")


def first_word(text: str) -> str:
    """The first alphabetic word of a sentence in lower case, or an empty string."""
    match = _FIRST_WORD.search(text)
    return match.group(0).lower() if match else ""


def opener_kind(text: str) -> str:
    """'pointing' when the sentence starts with a pointing word, 'connective' when with a connective, else ''."""
    word = first_word(text)
    if word in POINTING:
        return "pointing"
    if word in CONNECTIVES:
        return "connective"
    return ""


def dangling_units(unit_ids: list[str], paper_units: dict[str, dict], kind: str = "pointing") -> list[str]:
    """Unit ids of one paper whose sentence opens with `kind` while the previous sentence of the paper is not in `unit_ids`.

    `paper_units` maps a unit id to its unit dict (`sentence_id`, `text`) for that paper only (unit ids repeat across papers).
    """
    by_sentence = {unit["sentence_id"]: unit_id for unit_id, unit in paper_units.items()}
    carried = set(unit_ids)
    found = []
    for unit_id in unit_ids:
        unit = paper_units.get(unit_id)
        if unit is None or unit["sentence_id"] <= 1 or opener_kind(unit["text"]) != kind:
            continue
        if by_sentence.get(unit["sentence_id"] - 1) not in carried:
            found.append(unit_id)
    return found


def load_reports(db_path: str) -> list[dict]:
    """Every saved report of a SQLite report database as a dict, sorted by question."""
    connection = sqlite3.connect(db_path)
    try:
        rows = [json.loads(payload) for (payload,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()
    return sorted(rows, key=lambda row: row["question"])


def scan_report(report: dict, kind: str = "pointing") -> dict:
    """Counts of one report: edge ends and written sentences, and how many of them carry a dangling sentence."""
    units: dict[str, dict[str, dict]] = {}
    for unit in report["units"]:
        units.setdefault(unit["paper_id"], {})[unit["unit_id"]] = unit
    ends = dangling_ends = 0
    for edge in report.get("edges", []):  # reports saved before `edges` existed have none
        for paper_key, ids_key in (("a_paper_id", "a_unit_ids"), ("b_paper_id", "b_unit_ids")):
            ends += 1
            unit_ids = edge.get(ids_key) or [edge[ids_key[:-1]]]  # older reports hold one `a_unit_id` / `b_unit_id`
            if dangling_units(unit_ids, units.get(edge[paper_key], {}), kind):
                dangling_ends += 1
    # the label of a written sentence names its papers; a unit id of the trace is read in every cited paper that has it
    label_paper = {ref["label"]: ref["paper_id"] for ref in report["references"]}
    sentences = dangling_sentences = 0
    for sentence in report["writer_trace"]:
        if not sentence.get("unit_ids"):
            continue
        papers = [label_paper[m] for m in re.findall(r"R\d+", " ".join(re.findall(r"\[[^\]]*\]", sentence["text"]))) if m in label_paper]
        sentences += 1
        if any(dangling_units(sentence["unit_ids"], units.get(paper, {}), kind) for paper in papers):
            dangling_sentences += 1
    return {"ends": ends, "dangling_ends": dangling_ends, "sentences": sentences, "dangling_sentences": dangling_sentences}


def scan(db_path: str, kind: str = "pointing") -> dict:
    """Per-target counts and totals of an arm database."""
    rows = []
    for report in load_reports(db_path):
        rows.append({"question": report["question"], **scan_report(report, kind)})
    total = {key: sum(row[key] for row in rows) for key in ("ends", "dangling_ends", "sentences", "dangling_sentences")}
    return {"targets": len(rows), "total": total, "per_target": rows}


def share(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", action="append", required=True, help="name=path of a report database (repeat)")
    parser.add_argument("--kind", default="pointing", choices=["pointing", "connective"])
    parser.add_argument("--out", help="write the per-target counts as JSON")
    args = parser.parse_args()
    results = {}
    for item in args.arm:
        name, path = item.split("=", 1)
        results[name] = scan(path, args.kind)
        total = results[name]["total"]
        shares = [share(r["dangling_ends"], r["ends"]) for r in results[name]["per_target"]]
        print(
            f"{name:14s} edge ends {total['dangling_ends']}/{total['ends']} = {share(total['dangling_ends'], total['ends']):.3f} dangling"
            f" (per-target mean {statistics.mean(shares):.3f}); written sentences {total['dangling_sentences']}/{total['sentences']}"
            f" = {share(total['dangling_sentences'], total['sentences']):.3f}"
        )
    names = list(results)
    if len(names) > 1:  # the first arm is the baseline; paired by target on the share of dangling edge ends
        from scripts.blind_compare import wilcoxon_signed_rank

        base = {r["question"]: share(r["dangling_ends"], r["ends"]) for r in results[names[0]]["per_target"]}
        for name in names[1:]:
            other = {r["question"]: share(r["dangling_ends"], r["ends"]) for r in results[name]["per_target"]}
            diffs = [other[q] - base[q] for q in sorted(base) if q in other]
            print(
                f"{name} against {names[0]}: mean difference {statistics.mean(diffs):+.4f} in the share of dangling ends, "
                f"higher on {sum(d > 0 for d in diffs)}, lower on {sum(d < 0 for d in diffs)}, Wilcoxon p = {wilcoxon_signed_rank(diffs, seed=0):.4f}"
            )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
