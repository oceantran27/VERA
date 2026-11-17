"""Feasibility scan for "reported limitations" (0 LLM calls, 0 API calls, reads the given papers file only).

Question: how many early abstract sentences of the later papers of a target state a limitation of earlier work, and is
that limitation still open in the same pool? This script answers the first half by counting and prepares the second half
as a hand-read sheet.

Candidate rule (a heuristic, not taken from a paper; the markers are listed in `MARKERS` and counted separately in the
output so a marker that mostly fires on the paper's own contrast shows up):
  * the paper belongs to the later half of its target: year >= median year of the papers of that target that have a year
    (papers without a year are never candidates and are counted);
  * the sentence is one of the first `--positions` sentences of the abstract (1:1 split of `sentence_splitter.py`);
  * the sentence matches one marker.

The sheet draws `--sample` candidates with a fixed seed, at most `--per-target-max` per target. The reader fills:
  `limitation_of_prior_work`  y = the sentence says earlier work or methods fall short; n = the contrast is about the
                              paper's own result or something else; u = cannot tell
  `open_in_pool`              y = no other paper of the same pool (listed in `later_in_pool`) addresses it; n = another
                              paper of the pool addresses it; u = cannot tell (only for rows labelled y above)
The sheet is not blind to anything that matters here: there is no arm to hide. Read it in one sitting.

    PYTHONPATH=. python scripts/gap_candidates.py --papers-file data/oarw/test_50/papers.json --out-dir data/oarw/test_50/gap_scan
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Optional

from app.utils.sentence_splitter import split_abstract_into_sentences

MARKERS: dict[str, re.Pattern[str]] = {
    "however": re.compile(r"\bhowever\b", re.I),
    "despite": re.compile(r"\bdespite\b", re.I),
    "although": re.compile(r"\balthough\b", re.I),
    "yet": re.compile(r"(?:^|[.;]\s+)yet\b|\byet,", re.I),
    "nevertheless": re.compile(r"\bnevertheless\b", re.I),
    "remains_challenge": re.compile(r"\bremains?\b[^.]{0,40}\b(?:challenge|challenging|problem|difficult)\b", re.I),
    "suffer_from": re.compile(r"\bsuffers?\s+from\b|\bsuffering\s+from\b", re.I),
    "hindered_by": re.compile(r"\bhindered\s+by\b", re.I),
    "bottleneck": re.compile(r"\bbottlenecks?\b", re.I),
    "expensive": re.compile(r"\b(?:computationally|prohibitively)\s+expensive\b", re.I),
}


def matched_markers(sentence: str) -> list[str]:
    return [name for name, pattern in MARKERS.items() if pattern.search(sentence)]


def scan_target(question: str, papers: list[dict], positions: int) -> dict:
    years = [paper["year"] for paper in papers if paper.get("year") is not None]
    median = statistics.median(years) if years else None
    candidates = []
    for paper in papers:
        year = paper.get("year")
        if median is None or year is None or year < median:
            continue
        sentences = split_abstract_into_sentences(paper.get("abstract") or "")
        for position, sentence in enumerate(sentences[:positions], start=1):
            found = matched_markers(sentence.text)
            if found:
                later = sorted(
                    f"{other['year']}: {other['title']}"
                    for other in papers
                    if other["id"] != paper["id"] and other.get("year") is not None and other["year"] >= year
                )
                candidates.append(
                    {
                        "paper_id": paper["id"],
                        "title": paper["title"],
                        "year": year,
                        "position": position,
                        "markers": found,
                        "text": sentence.text,
                        "later_in_pool": " | ".join(later),
                    }
                )
    return {
        "papers": len(papers),
        "papers_without_year": len(papers) - len(years),
        "median_year": median,
        "later_half_papers": sum(1 for p in papers if median is not None and p.get("year") is not None and p["year"] >= median),
        "candidates": candidates,
    }


def run(papers_file: Path, positions: int, sample: int, per_target_max: int, seed: int) -> tuple[dict, list[dict]]:
    by_question: dict[str, list[dict]] = json.loads(papers_file.read_text(encoding="utf-8"))
    targets = []
    for index, (question, papers) in enumerate(by_question.items(), start=1):
        result = scan_target(question, papers, positions)
        result["target"] = index
        targets.append(result)

    per_marker = Counter(marker for t in targets for c in t["candidates"] for marker in c["markers"])
    per_position = Counter(c["position"] for t in targets for c in t["candidates"])
    counts = [len(t["candidates"]) for t in targets]
    summary = {
        "targets": len(targets),
        "papers": sum(t["papers"] for t in targets),
        "papers_without_year": sum(t["papers_without_year"] for t in targets),
        "later_half_papers": sum(t["later_half_papers"] for t in targets),
        "candidates": sum(counts),
        "papers_with_candidate": sum(len({c["paper_id"] for c in t["candidates"]}) for t in targets),
        "targets_with_ge_1": sum(n >= 1 for n in counts),
        "targets_with_ge_2": sum(n >= 2 for n in counts),
        "targets_with_ge_3": sum(n >= 3 for n in counts),
        "candidates_per_target": {"min": min(counts), "median": statistics.median(counts), "max": max(counts)},
        "per_marker": dict(per_marker.most_common()),
        "per_position": dict(sorted(per_position.items())),
        "positions": positions,
    }

    rng = random.Random(seed)
    pool = [(t["target"], c) for t in targets for c in t["candidates"]]
    rng.shuffle(pool)
    taken: Counter = Counter()
    rows = []
    for target, candidate in pool:
        if len(rows) >= sample:
            break
        if taken[target] >= per_target_max:
            continue
        taken[target] += 1
        rows.append({"target": target, **candidate})
    rng.shuffle(rows)
    return summary, rows


def write_outputs(out_dir: Path, summary: dict, rows: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["row", "target", "paper_id", "year", "position", "markers", "text", "later_in_pool", "limitation_of_prior_work", "open_in_pool", "note"]
    with (out_dir / "sheet.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for number, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "row": number,
                    "target": row["target"],
                    "paper_id": row["paper_id"],
                    "year": row["year"],
                    "position": row["position"],
                    "markers": ",".join(row["markers"]),
                    "text": row["text"],
                    "later_in_pool": row["later_in_pool"],
                    "limitation_of_prior_work": "",
                    "open_in_pool": "",
                    "note": "",
                }
            )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--papers-file", type=Path, default=Path("data/oarw/test_50/papers.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/oarw/test_50/gap_scan"))
    parser.add_argument("--positions", type=int, default=3)
    parser.add_argument("--sample", type=int, default=30)
    parser.add_argument("--per-target-max", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args(argv)
    summary, rows = run(args.papers_file, args.positions, args.sample, args.per_target_max, args.seed)
    write_outputs(args.out_dir, summary, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"sheet rows: {len(rows)} -> {args.out_dir / 'sheet.csv'}")


if __name__ == "__main__":
    main()
