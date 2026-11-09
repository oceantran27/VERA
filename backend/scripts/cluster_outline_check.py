#!/usr/bin/env python3
"""Offline check of the algorithmic paper grouping (`group_papers`, refactor plan Step 1; 0 LLM calls).

For each target of an OARelatedWork split it groups the cited papers and reports, per setting, the number of groups, the
share of the largest group, how many one-paper communities and cap merges the repair needed, the stability across seeds
(adjusted Rand index between seed 0 and seeds 1-4) and the pair agreement with the human paragraphs (F1 of the paper
pairs co-cited in one paragraph, and its margin over a shuffle of the papers over groups of the same sizes; a
secondary number, see evidence.md section 8.12).

The grid is meant for the dev split (`sample`). On `test` only the frozen constants of `outline.py` are evaluated, so the
test targets are not used to choose a setting.
Run from backend/:  python scripts/cluster_outline_check.py [--split sample|test] [--model BAAI/bge-small-en-v1.5]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from app.config import Settings
from app.models import Paper
from app.services.outline import CLUSTER_NEIGHBOURS, CLUSTER_RESOLUTION, embed_papers, group_papers
from app.store import SQLiteReportStore

ROOT = Path("data/oarw")
SEEDS = (0, 1, 2, 3, 4)
SHUFFLES = 100
GRID = [(k, r) for k in (3, 5) for r in (0.8, 1.0, 1.2)]


def human_groups(markdown: str, label_to_index: dict[str, int]) -> list[list[int]]:
    """Paper indices cited in each paragraph of the human text."""
    groups = []
    for paragraph in re.split(r"\n\s*\n", markdown.split("## References")[0]):
        indices = sorted({label_to_index[f"R{n}"] for n in re.findall(r"\[R(\d+)\]", paragraph) if f"R{n}" in label_to_index})
        if indices:
            groups.append(indices)
    return groups


def pairs(groups: list[list[int]]) -> set[tuple[int, int]]:
    return {pair for group in groups for pair in itertools.combinations(sorted(set(group)), 2)}


def pair_f1(predicted: set, gold: set) -> float:
    overlap = len(predicted & gold)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def adjusted_rand(left: list[list[int]], right: list[list[int]], count: int) -> float:
    def labels(groups: list[list[int]]) -> list[int]:
        out = [0] * count
        for number, group in enumerate(groups):
            for index in group:
                out[index] = number
        return out

    a, b = labels(left), labels(right)
    table: dict[tuple[int, int], int] = {}
    for x, y in zip(a, b):
        table[(x, y)] = table.get((x, y), 0) + 1
    comb = lambda n: n * (n - 1) / 2  # noqa: E731
    sum_cells = sum(comb(v) for v in table.values())
    sum_a = sum(comb(a.count(x)) for x in set(a))
    sum_b = sum(comb(b.count(y)) for y in set(b))
    expected = sum_a * sum_b / comb(count) if count > 1 else 0.0
    maximum = (sum_a + sum_b) / 2
    return 1.0 if maximum == expected else (sum_cells - expected) / (maximum - expected)


def load_targets(split: str, model: str) -> list[dict]:
    settings = Settings().model_copy(update={"local_embedding_model": model})
    questions = json.loads((ROOT / split / "questions.json").read_text(encoding="utf-8"))
    papers_by_question = json.loads((ROOT / split / "papers.json").read_text(encoding="utf-8"))
    store = SQLiteReportStore(str(ROOT / split / "human.db"))
    human = {}
    for summary in store.list_reports(limit=500):
        report = store.get(summary.id)
        human[report.question] = report
    targets = []
    for item in questions:
        papers = [Paper(**paper) for paper in papers_by_question[item["question"]]]
        report = human[item["question"]]
        index_of = {paper.id: i for i, paper in enumerate(papers)}
        label_to_index = {ref.label: index_of[ref.paper_id] for ref in report.references if ref.paper_id in index_of}
        embeddings = embed_papers(papers, settings)
        targets.append(
            {
                "id": item["id"],
                "count": len(papers),
                "years": [paper.year for paper in papers],
                "similarity": embeddings @ embeddings.T,
                "human": human_groups(report.related_work_markdown, label_to_index),
            }
        )
    return targets


def evaluate(targets: list[dict], neighbours: int, resolution: float) -> dict[str, float]:
    rng = random.Random(0)
    rows = []
    for target in targets:
        runs = [group_papers(target["similarity"], target["years"], neighbours, resolution, seed) for seed in SEEDS]
        groups, diagnostics = runs[0]
        gold = pairs(target["human"])
        cited = sorted({i for group in target["human"] for i in group})
        scored = [[i for i in group if i in set(cited)] for group in groups]
        scored = [group for group in scored if group]
        f1 = pair_f1(pairs(scored), gold) if gold else float("nan")
        ids, sizes, null = list(cited), [len(g) for g in scored], []
        for _ in range(SHUFFLES):
            rng.shuffle(ids)
            position, shuffled = 0, []
            for size in sizes:
                shuffled.append(ids[position : position + size])
                position += size
            null.append(pair_f1(pairs(shuffled), gold) if gold else float("nan"))
        rows.append(
            {
                "groups": len(groups),
                "largest": max(len(g) for g in groups) / target["count"],
                "one_paper_communities": sum(1 for size in diagnostics["communities"] if size == 1),
                "cap_merges": diagnostics["cap_merges"],
                "ari": statistics.mean(adjusted_rand(groups, other[0], target["count"]) for other in runs[1:]),
                "margin": f1 - statistics.mean(null),
            }
        )
    return {key: statistics.mean(row[key] for row in rows if row[key] == row[key]) for key in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("sample", "test"), default="sample")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()
    targets = load_targets(args.split, args.model)
    human_sizes = [len(t["human"]) for t in targets]
    print(f"split {args.split}, {len(targets)} targets, model {args.model}; human paragraphs per target: mean {statistics.mean(human_sizes):.2f}")
    settings = GRID if args.split == "sample" else [(CLUSTER_NEIGHBOURS, CLUSTER_RESOLUTION)]
    print(f"{'neighbours':>10} {'resolution':>10} {'groups':>7} {'largest':>8} {'1-paper comm.':>13} {'cap merges':>10} {'ARI':>6} {'margin':>7}")
    for neighbours, resolution in settings:
        r = evaluate(targets, neighbours, resolution)
        print(
            f"{neighbours:>10} {resolution:>10.1f} {r['groups']:>7.2f} {r['largest']:>8.2f} {r['one_paper_communities']:>13.2f}"
            f" {r['cap_merges']:>10.2f} {r['ari']:>6.2f} {r['margin']:>+7.3f}"
        )


if __name__ == "__main__":
    main()
