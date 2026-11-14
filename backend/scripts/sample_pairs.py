"""Blind pair sample for hand-labelling the P3 relations (reads saved reports, 0 LLM calls, local embeddings only).

The pool is every unordered paper pair inside one P2 section (cluster) of the saved reports: the "General context"
section and sections with fewer than 2 papers are skipped, and a pair that shares several sections is kept once. Pairs
whose papers touch the topics of the prompt examples (`EXCLUDE_KEYWORDS`, `--exclude-keyword` adds more) are dropped so
the prompt examples do not contaminate the sample. The remaining pairs are cut into three equal-size strata by the cosine
of the two papers' title + abstract embeddings (local model, as in P2), then drawn with a fixed seed: round-robin over
the strata, at most `--per-question-max` pairs per target.

The sheet is blind: it shows the section name (the topic the P3 prompt sees), both papers in random order as A and B with
title, year and the original abstract sentences numbered 1..k in abstract order, and holds no P3 output. The rows are
shuffled, so the strata are not visible. How to label a pair (one label, the first that applies in this order):
`conflict` (one paper challenges or contradicts the other) > `builds_on` (the later paper extends or adapts the
earlier one; write A or B in `later`) > `support` (the same specific idea, finding, assumption or limitation) >
`alternative` (same problem, each takes its own different approach, listable as branches of one umbrella) > `neutral`
(not the same problem, or only the same topic). `a_sentence` / `b_sentence` are optional: the sentence numbers of the
sheet that show the relation (used to compare with branch A of P3). Background knowledge may be used to understand the
abstracts; label before looking at any P3 output.

The key file maps each row to the report, section, paper ids and citation labels (`R1..`, assigned by code from the paper
order, so a rerun of the same papers gives the same labels), the stratum and the cosine. The sheet numbers are positions
in the paper's units (`ResearchReport.units`, sorted by `sentence_id`); map them back with the same report.

    PYTHONPATH=. python scripts/sample_pairs.py --db data/oarw/test/lean-edge-r1.db --out-dir data/oarw/test/pair_sample
"""
from __future__ import annotations

import argparse
import csv
import itertools
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import Settings
from app.models import Paper, ResearchReport
from app.services.group_plan import GENERAL_CONTEXT_HEADING
from app.services.outline import embed_papers
from app.store import SQLiteReportStore

STRATA = ("low", "mid", "high")
# Topics of the five constructed examples of the P3 prompt draft (low-rank adaptation, detection without manual labels,
# efficient attention, robustness to distribution shift, long-context models); a pair with a paper on one of them is dropped.
EXCLUDE_KEYWORDS = (
    "low-rank", "low rank", "lora", "object detection", "bounding box", "efficient attention", "sparse attention",
    "linear attention", "distribution shift", "long-context", "long context",
)
SHEET_COLUMNS = [
    "row", "topic", "paper_a", "abstract_a", "paper_b", "abstract_b", "label", "later", "a_sentence", "b_sentence", "note",
]
KEY_COLUMNS = [
    "row", "report_id", "question", "section", "paper_a_id", "label_a", "paper_b_id", "label_b", "stratum", "cosine",
]


def section_pairs(report: ResearchReport) -> list[tuple[str, str, str]]:
    """(section name, paper id, paper id) of every pair inside one section, each paper pair once (first section wins)."""
    if report.outline is None:
        return []
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[str, str, str]] = []
    for section in report.outline.sections:
        if section.name == GENERAL_CONTEXT_HEADING or len(section.paper_ids) < 2:
            continue
        for a_id, b_id in itertools.combinations(section.paper_ids, 2):
            key = frozenset((a_id, b_id))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((section.name, a_id, b_id))
    return pairs


def touches_excluded(paper: Paper, keywords: tuple[str, ...]) -> bool:
    text = f"{paper.title} {paper.abstract or ''}".lower()
    return any(keyword in text for keyword in keywords)


def assign_strata(cosines: list[float]) -> list[str]:
    """Three equal-size strata by rank of the cosine (the last stratum takes the remainder)."""
    order = sorted(range(len(cosines)), key=lambda index: cosines[index])
    size = len(cosines) // 3
    names = [""] * len(cosines)
    for rank, index in enumerate(order):
        names[index] = STRATA[min(rank // size, 2)] if size else STRATA[0]
    return names


def draw(rows: list[dict], n: int, per_question_max: int, rng: random.Random) -> list[dict]:
    """Round-robin over the strata of the shuffled pool, at most `per_question_max` pairs per report, up to `n` pairs."""
    queues = {stratum: [row for row in rows if row["stratum"] == stratum] for stratum in STRATA}
    for queue in queues.values():
        rng.shuffle(queue)
    taken: list[dict] = []
    per_report: Counter = Counter()
    while len(taken) < n and any(queues.values()):
        for stratum in STRATA:
            queue = queues[stratum]
            while queue and per_report[queue[-1]["report_id"]] >= per_question_max:
                queue.pop()
            if queue and len(taken) < n:
                row = queue.pop()
                per_report[row["report_id"]] += 1
                taken.append(row)
    return taken


def numbered_abstract(report: ResearchReport, paper: Paper) -> str:
    units = sorted((u for u in report.units if u.paper_id == paper.id), key=lambda u: u.sentence_id)
    if not units:
        return paper.abstract or ""
    return "\n".join(f"{position}. {unit.text}" for position, unit in enumerate(units, start=1))


def build_pool(reports: list[ResearchReport], keywords: tuple[str, ...], settings: Settings) -> tuple[list[dict], int]:
    """Every eligible pair with its cosine and stratum, and the number of pairs dropped by the keyword filter."""
    rows: list[dict] = []
    dropped = 0
    for report in reports:
        papers = {paper.id: paper for paper in report.papers}
        label_of = {ref.paper_id: ref.label for ref in report.references}
        kept = []
        for section, a_id, b_id in section_pairs(report):
            if a_id not in papers or b_id not in papers:
                continue
            if touches_excluded(papers[a_id], keywords) or touches_excluded(papers[b_id], keywords):
                dropped += 1
                continue
            kept.append((section, a_id, b_id))
        if not kept:
            continue
        ids = sorted({paper_id for _, a_id, b_id in kept for paper_id in (a_id, b_id)})
        vectors = embed_papers([papers[paper_id] for paper_id in ids], settings)
        index = {paper_id: position for position, paper_id in enumerate(ids)}
        for section, a_id, b_id in kept:
            rows.append(
                {
                    "report_id": report.id,
                    "question": report.question[:80].replace("\n", " "),
                    "section": section,
                    "paper_a_id": a_id,
                    "paper_b_id": b_id,
                    "label_a": label_of.get(a_id, ""),
                    "label_b": label_of.get(b_id, ""),
                    "cosine": float(np.dot(vectors[index[a_id]], vectors[index[b_id]])),
                }
            )
    for row, stratum in zip(rows, assign_strata([row["cosine"] for row in rows])):
        row["stratum"] = stratum
    return rows, dropped


def write_sheets(sample: list[dict], reports: dict[str, ResearchReport], out_dir: Path, rng: random.Random) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shuffled = list(sample)
    rng.shuffle(shuffled)
    with open(out_dir / "sheet.csv", "w", newline="", encoding="utf-8-sig") as sheet_file, open(
        out_dir / "key.csv", "w", newline="", encoding="utf-8"
    ) as key_file:
        sheet, key = csv.writer(sheet_file), csv.writer(key_file)
        sheet.writerow(SHEET_COLUMNS)
        key.writerow(KEY_COLUMNS)
        for number, row in enumerate(shuffled, start=1):
            report = reports[row["report_id"]]
            papers = {paper.id: paper for paper in report.papers}
            if rng.random() < 0.5:  # random A/B order, so the cluster order is not visible
                row["paper_a_id"], row["paper_b_id"] = row["paper_b_id"], row["paper_a_id"]
                row["label_a"], row["label_b"] = row["label_b"], row["label_a"]
            a, b = papers[row["paper_a_id"]], papers[row["paper_b_id"]]
            sheet.writerow(
                [number, row["section"], f"{a.title} ({a.year or 'n.d.'})", numbered_abstract(report, a),
                 f"{b.title} ({b.year or 'n.d.'})", numbered_abstract(report, b), "", "", "", "", ""]
            )
            key.writerow([number] + [row[column] if column != "cosine" else f"{row[column]:.4f}" for column in KEY_COLUMNS[1:]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="saved reports with a P2 outline (units are read from them)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n", type=int, default=45)
    parser.add_argument("--per-question-max", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exclude-keyword", action="append", default=[], help="lower-case phrase added to the defaults")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    keywords = EXCLUDE_KEYWORDS + tuple(keyword.lower() for keyword in args.exclude_keyword)

    store = SQLiteReportStore(args.db)
    reports = [store.get(summary.id) for summary in sorted(store.list_reports(1000), key=lambda s: s.question)]
    reports = [report for report in reports if report is not None]
    pool, dropped = build_pool(reports, keywords, Settings())
    sample = draw(pool, args.n, args.per_question_max, rng)
    write_sheets(sample, {report.id: report for report in reports}, Path(args.out_dir), rng)

    print(f"{len(reports)} reports; pool {len(pool)} pairs after dropping {dropped} that touch an example topic")
    print("pool strata:", dict(Counter(row["stratum"] for row in pool)))
    print("sample strata:", dict(Counter(row["stratum"] for row in sample)))
    print("sample per report:", sorted(Counter(row["report_id"] for row in sample).values(), reverse=True))
    print(f"wrote {len(sample)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
