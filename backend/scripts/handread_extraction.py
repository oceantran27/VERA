"""Hand-read pilot of P0c/P1/P2 (DEC-EVAL-19): pick papers, extract, draw the sample, count the author's marks.

Steps, run from `backend/` in this order (only `papers` and `extract` call paid APIs):
    python scripts/handread_extraction.py papers            # 10 questions x ranks 5 and 15 -> papers.json
    python scripts/handread_extraction.py extract           # extract_paper_units on each paper -> units.json
    python scripts/handread_extraction.py sheet --seed 1    # 60 random units -> sheet_seed<k>.csv (offline)
    python scripts/handread_extraction.py count sheet_seed1.csv   # error counts against the thresholds (offline)
"""

from __future__ import annotations

import numpy  # noqa: F401  Must be imported before dspy to avoid lazy_import circular dependency

import argparse
import asyncio
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.stats import beta

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.llm import dspy_context
from app.models import Paper, SentenceUnit
from app.services.pipeline import extract_paper_units
from app.services.search import PAPER_LIMIT, SearchAgent
from app.utils.sentence_splitter import split_abstract_into_sentences

DATA_DIR = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "handread"
QUESTIONS = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "data" / "benchmark_questions.json"
QUESTION_STEP = 4  # Q04, Q08, ..., Q40
RANKS = (5, 15)  # 1-based ranks in the 20-paper search result
SAMPLE_SIZE = 60
# DEC-EVAL-19: column -> largest error count that still passes.
THRESHOLDS = {"alteration": 1, "omission": 2, "ambiguity": 4, "over_decomposition": 4, "wrong_role": 4, "wrong_mention": 4}
UNIT_ERRORS = ("alteration", "ambiguity", "over_decomposition")  # a unit with one of these is not read for role/mentions
COLUMNS = ["row", "paper_id", "sentence_id", "sentence", "sibling_units", "unit", "role", "mentions", *THRESHOLDS]


def upper_bound(errors: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound of the error rate."""
    return 1.0 if errors >= n else float(beta.ppf(0.95, errors + 1, n - errors))


def select_questions() -> list[dict]:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    return [q for q in questions if int(q["id"][1:]) % QUESTION_STEP == 0 and int(q["id"][1:]) <= 40]


async def cmd_papers() -> None:
    settings = get_settings()
    agent = SearchAgent(settings.semantic_scholar_api_key, settings=settings, embedder=EmbeddingService(settings))
    chosen: list[dict] = []
    for q in select_questions():
        with dspy_context(settings):
            results = await agent.run(q["question"], limit=PAPER_LIMIT)
        for rank in RANKS:
            paper = results.papers[rank - 1]
            chosen.append({"question_id": q["id"], "rank": rank, **paper.model_dump()})
        print(f"{q['id']}: {len(results.papers)} papers")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "papers.json").write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(chosen)} papers saved to {DATA_DIR / 'papers.json'}")


def cmd_extract() -> None:
    settings = get_settings()
    rows = json.loads((DATA_DIR / "papers.json").read_text(encoding="utf-8"))
    out: list[dict] = []
    for index, row in enumerate(rows, start=1):
        paper = Paper(**{k: v for k, v in row.items() if k not in ("question_id", "rank")})
        try:
            units, warnings = extract_paper_units(paper, settings)
            out.append({"question_id": row["question_id"], "rank": row["rank"], "paper_id": paper.id, "abstract": paper.abstract,
                        "units": [u.model_dump() for u in units], "warnings": warnings})
            print(f"[{index:02d}/{len(rows)}] {paper.id}: {len(units)} units, {len(warnings)} warnings")
        except Exception as exc:  # per-paper fault isolation
            out.append({"question_id": row["question_id"], "rank": row["rank"], "paper_id": paper.id, "abstract": paper.abstract,
                        "units": [], "warnings": [], "error": str(exc)[:200]})
            print(f"[{index:02d}/{len(rows)}] {paper.id}: ERROR {exc}")
        (DATA_DIR / "units.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    failed = [r["paper_id"] for r in out if "error" in r]
    print(f"Saved {DATA_DIR / 'units.json'}; failed papers: {failed or 'none'}")


def cmd_sheet(seed: int) -> None:
    papers = json.loads((DATA_DIR / "units.json").read_text(encoding="utf-8"))
    pool: list[tuple[dict, SentenceUnit]] = [(p, SentenceUnit(**u)) for p in papers for u in p["units"]]
    sample = random.Random(seed).sample(pool, SAMPLE_SIZE)
    sample.sort(key=lambda item: (item[0]["paper_id"], item[1].sentence_id, item[1].unit_id))
    path = DATA_DIR / f"sheet_seed{seed}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row, (paper, unit) in enumerate(sample, start=1):
            sentence = next(s for s in split_abstract_into_sentences(paper["abstract"]) if s.sentence_id == unit.sentence_id)
            siblings = [u["text"] for u in paper["units"] if u["sentence_id"] == unit.sentence_id]
            mentions = "; ".join(f"{m.text} [{m.entity_type}]" for m in unit.mentions)
            writer.writerow([row, paper["paper_id"], unit.sentence_id, sentence.text, " || ".join(siblings), unit.text,
                             unit.role, mentions, *[""] * len(THRESHOLDS)])
    print(f"{SAMPLE_SIZE} of {len(pool)} units written to {path}. Mark an error with any character in its column.")


def cmd_count(sheet: str) -> None:
    with open(DATA_DIR / sheet, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    marked = lambda row, column: bool((row[column] or "").strip())  # noqa: E731
    correct = [r for r in rows if not any(marked(r, c) for c in UNIT_ERRORS)]
    # omission is judged on all units of a sentence, so it counts once per sentence
    omitted = {(r["paper_id"], r["sentence_id"]) for r in rows if marked(r, "omission")}
    counts = {
        "alteration": sum(marked(r, "alteration") for r in rows),
        "omission": len(omitted),
        "ambiguity": sum(marked(r, "ambiguity") for r in rows),
        "over_decomposition": sum(marked(r, "over_decomposition") for r in rows),
        "wrong_role": sum(marked(r, "wrong_role") for r in correct),
        "wrong_mention": sum(marked(r, "wrong_mention") for r in correct),
    }
    print(f"{len(rows)} units read; {len(correct)} judged correct (read for role and mentions)")
    for column, limit in THRESHOLDS.items():
        n = len(correct) if column in ("wrong_role", "wrong_mention") else len(rows)
        verdict = "PASS" if counts[column] <= limit else "FAIL"
        print(f"{column:20s} {counts[column]}/{n}  limit {limit}  upper bound {upper_bound(counts[column], n):.1%}  {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("papers")
    sub.add_parser("extract")
    sheet = sub.add_parser("sheet")
    sheet.add_argument("--seed", type=int, required=True)
    count = sub.add_parser("count")
    count.add_argument("sheet")
    args = parser.parse_args()
    if args.command == "papers":
        asyncio.run(cmd_papers())
    elif args.command == "extract":
        cmd_extract()
    elif args.command == "sheet":
        cmd_sheet(args.seed)
    else:
        cmd_count(args.sheet)


if __name__ == "__main__":
    main()
