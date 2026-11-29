"""Are the sentences built on paper pairs that no edge connects read as less supported? (0 LLM calls; evidence.md 6.27)

`Relate` joins papers by union-find for `support` and `alternative`, so a group of three or more papers can contain a pair
that no edge judged. This script takes every multi-paper sentence of an arm, lists the pairs of papers it cites and marks
the sentence `complete` when every pair has an edge of the sentence's own relation, `incomplete` otherwise. It joins the
majority label of the three readers (blind sheets built by `scripts/blind_compare.py build`) and prints the label counts of
the two classes, with Fisher's exact test on the supported share.

    PYTHONPATH=. python scripts/group_pairs_check.py --db data/oarw/test_50/vera-q-r1.db --arm vera \
        --sheets data/oarw/test_50/handread_graph_v2_r1 data/oarw/test_50/handread_graph_v2_r2 data/oarw/test_50/handread_graph_v2_r3
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import re
import sqlite3
from math import comb
from pathlib import Path

SEVERITY = ("supported", "connective_only", "over_attribution", "unsupported")  # tie order of blind_compare.py
CITED = re.compile(r"\[([^\]]*)\]")
LABEL = re.compile(r"R\d+")
PAIR_RELATIONS = ("conflict", "builds_on")  # one group per edge: never incomplete
JOINED_RELATIONS = ("support", "alternative")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def majority(labels: list[str]) -> str:
    """The label most readers gave; when all differ, the middle one in SEVERITY (the rule of blind_compare.py)."""
    top = collections.Counter(labels).most_common()
    if top[0][1] >= 2:
        return top[0][0]
    return sorted(labels, key=SEVERITY.index)[len(labels) // 2]


def read_labels(sheet_dirs: list[Path], arm: str) -> dict[str, list[str]]:
    """{sentence: labels of the readers} for the rows of one arm; repeated rows are left out."""
    labels: dict[str, list[str]] = collections.defaultdict(list)
    for directory in sheet_dirs:
        with open(directory / "key.csv", encoding="utf-8-sig") as handle:
            key = {int(row["row"]): row for row in csv.DictReader(handle)}
        with open(directory / "sheet.csv", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                entry = key[int(row["row"])]
                if entry["arm"] == arm and not entry["repeat_of"]:
                    labels[normalise(row["sentence"])].append(row["label"].strip())
    return dict(labels)


def sentence_rows(db_path: str, labels: dict[str, list[str]]) -> list[dict]:
    """One row per read sentence that cites two or more papers: its relation, the pairs it cites, how many pairs have an edge."""
    connection = sqlite3.connect(db_path)
    try:
        reports = [json.loads(payload) for (payload,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()
    rows = []
    for report in reports:
        paper_of = {ref["label"]: ref["paper_id"] for ref in report["references"]}
        edges: dict[str, set] = collections.defaultdict(set)
        for edge in report["edges"]:
            edges[edge["relation"]].add(frozenset((edge["a_paper_id"], edge["b_paper_id"])))
        for trace in report["writer_trace"]:
            text = normalise(trace["text"])
            if text not in labels:
                continue
            cited = sorted({paper_of[mark] for group in CITED.findall(trace["text"]) for mark in LABEL.findall(group)})
            if len(cited) < 2:
                continue
            pairs = list(itertools.combinations(cited, 2))
            judged = sum(1 for pair in pairs if frozenset(pair) in edges[trace["relation"]])
            rows.append({"relation": trace["relation"], "papers": len(cited), "pairs": len(pairs), "judged": judged,
                         "label": majority(labels[text])})
    return rows


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test of the 2x2 table [[a, b], [c, d]] (sum of the probabilities not above the observed one)."""
    total, first_row, first_col = a + b + c + d, a + b, a + c

    def probability(x: int) -> float:
        return comb(first_col, x) * comb(total - first_col, first_row - x) / comb(total, first_row)

    observed = probability(a)
    low, high = max(0, first_col - (c + d)), min(first_col, first_row)
    return sum(p for p in (probability(x) for x in range(low, high + 1)) if p <= observed + 1e-12)


def split_complete(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(complete, incomplete) among the sentences of the relations that join papers by union-find."""
    joined = [row for row in rows if row["relation"] in JOINED_RELATIONS]
    return [r for r in joined if r["judged"] == r["pairs"]], [r for r in joined if r["judged"] < r["pairs"]]


def summarise(rows: list[dict]) -> dict:
    complete, incomplete = split_complete(rows)
    supported = lambda group: sum(1 for row in group if row["label"] == "supported")  # noqa: E731
    result = {
        "sentences": len(rows),
        "by_relation": dict(collections.Counter(row["relation"] for row in rows)),
        "complete": len(complete),
        "incomplete": len(incomplete),
        "complete_supported": supported(complete),
        "incomplete_supported": supported(incomplete),
        "pairs": sum(row["pairs"] for row in rows if row["relation"] in JOINED_RELATIONS),
        "pairs_without_edge": sum(row["pairs"] - row["judged"] for row in rows if row["relation"] in JOINED_RELATIONS),
        "labels_complete": dict(collections.Counter(row["label"] for row in complete)),
        "labels_incomplete": dict(collections.Counter(row["label"] for row in incomplete)),
    }
    if complete and incomplete:
        a, c = result["complete_supported"], result["incomplete_supported"]
        result["fisher_p"] = fisher_two_sided(a, len(complete) - a, c, len(incomplete) - c)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="report database of the arm")
    parser.add_argument("--arm", required=True, help="arm name in key.csv of the blind sheets")
    parser.add_argument("--sheets", nargs="+", required=True, help="one folder per reader (key.csv and sheet.csv)")
    args = parser.parse_args()
    labels = read_labels([Path(p) for p in args.sheets], args.arm)
    rows = sentence_rows(args.db, labels)
    print(json.dumps(summarise(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
