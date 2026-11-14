#!/usr/bin/env python3
"""Draw a seeded sample of OARelatedWork test papers and write what the pipeline and the harness need.

Input is the downloaded `abstracts/test-00000-of-00001.parquet` (BUT-FIT/OARelatedWork). Each sampled target paper
becomes one benchmark item whose "question" is built from the target's title and abstract; its cited papers (all
with an abstract) are the paper set given to the pipeline instead of a search. The human-written Related Work of the
target is converted to the report format of the harness (`[Rn]` labels + `## References`) and saved as the
`human` arm so the same deterministic metrics can be computed on it.

Outputs in --out-dir: questions.json (benchmark format), papers.json ({question: [Paper dicts]}), human.db.
`--include DIR` copies the targets of an earlier sample (its questions.json, papers.json and human.db) first, keeps their
ids, excludes them from the draw and numbers the new targets after them, so a bigger sample extends a smaller one.
Run from backend/:  python scripts/oarw_prepare.py --n 10 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq

from app.models import Paper, ReportReference, ResearchReport, SynthesisOutput
from app.store import SQLiteReportStore

DEFAULT_PARQUET = "data/oarw/abstracts/test-00000-of-00001.parquet"
MIN_REFERENCED = 10  # heuristic (DEC-EVAL-20): the outline needs >= 2 papers per section
MAX_REFERENCED = 20  # N = 20 for every arm (DEC-ARCH-22)
QUESTION_TEMPLATE = 'Write the related work section for a paper titled "{title}". Abstract of the paper: {abstract}'


def sentences(node: Any):
    """Yield the sentence dicts (those with a `text`) of the nested section/paragraph lists of the dataset."""
    if isinstance(node, dict):
        if "text" in node:
            yield node
        else:
            yield from sentences(node.get("paragraphs", []))
    else:
        for child in node or []:
            yield from sentences(child)


def abstract_text(document: dict[str, Any]) -> str:
    return " ".join(s["text"].strip() for s in sentences(document["hierarchy"]) if s["text"].strip())


def to_paper(document: dict[str, Any]) -> Paper:
    return Paper(
        id=f"oarw:{document['id']}",
        title=document["title"],
        abstract=abstract_text(document),
        source="oarelatedwork",
        year=document.get("year") or None,
        authors=list(document.get("authors") or []),
        doi=document.get("doi") or None,
    )


def human_markdown(row: dict[str, Any], papers: list[Paper]) -> tuple[str, list[ReportReference]]:
    """Human Related Work with each resolvable citation span replaced by the `[Rn]` label of its cited paper."""
    label_of_bib = {}
    ids = {document["id"]: index + 1 for index, document in enumerate(row["referenced"])}
    for bib_index, entry in enumerate(row["bibliography"]):
        if entry["id"] in ids:
            label_of_bib[bib_index] = f"R{ids[entry['id']]}"
    paragraphs: list[str] = []
    for section in row["related_work"]:
        for paragraph in section["paragraphs"]:
            parts = []
            for sentence in paragraph:
                text = sentence["text"]
                spans = [c for c in sentence["citations"] if c["index"] in label_of_bib]
                for span in sorted(spans, key=lambda c: c["start"], reverse=True):
                    text = text[: span["start"]] + f"[{label_of_bib[span['index']]}]" + text[span["end"] :]
                parts.append(text.strip())
            paragraph_text = " ".join(part for part in parts if part)
            if paragraph_text:
                paragraphs.append(paragraph_text)
    body = "\n\n".join(paragraphs)
    cited = sorted({int(label[1:]) for label in label_of_bib.values() if f"[{label}]" in body})
    references = [
        ReportReference(label=f"R{n}", paper_id=papers[n - 1].id, title=papers[n - 1].title, source="oarelatedwork", year=papers[n - 1].year)
        for n in cited
    ]
    lines = [f"- [{ref.label}] {ref.title}" + (f" ({ref.year})" if ref.year else "") for ref in references]
    return body + "\n\n## References\n\n" + "\n".join(lines), references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", default=DEFAULT_PARQUET)
    parser.add_argument("--n", type=int, required=True, help="papers to draw from the eligible ones")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", default="data/oarw/sample")
    parser.add_argument("--exclude-questions", help="questions.json whose oarw_id targets are removed before drawing (keeps a test sample disjoint from dev)")
    parser.add_argument("--include", help="directory of an earlier sample whose targets are kept and extended by the new draw")
    args = parser.parse_args()

    columns = ["id", "title", "abstract", "related_work", "referenced", "bibliography", "fields_of_study", "year"]
    rows = pq.read_table(args.parquet, columns=columns).to_pylist()
    eligible = sorted(
        (r for r in rows if MIN_REFERENCED <= len(r["referenced"]) <= MAX_REFERENCED and r["title"] and abstract_text({"hierarchy": r["abstract"]})),
        key=lambda r: r["id"],
    )
    excluded_files = [path for path in (args.exclude_questions, f"{args.include}/questions.json" if args.include else None) if path]
    if excluded_files:
        excluded = {str(item["oarw_id"]) for path in excluded_files for item in json.loads(Path(path).read_text(encoding="utf-8"))}
        before = len(eligible)
        eligible = [r for r in eligible if str(r["id"]) not in excluded]
        print(f"Excluded {before - len(eligible)} targets listed in {', '.join(excluded_files)}")
    sample = random.Random(args.seed).sample(eligible, args.n)
    print(f"Eligible: {len(eligible)} of {len(rows)} (cited papers {MIN_REFERENCED}-{MAX_REFERENCED}); drew {len(sample)} with seed {args.seed}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    human_db = out / "human.db"
    human_db.unlink(missing_ok=True)
    store = SQLiteReportStore(str(human_db))
    questions: list[dict[str, str]] = []
    papers_by_question: dict[str, list[dict[str, Any]]] = {}
    if args.include:
        base = Path(args.include)
        questions = json.loads((base / "questions.json").read_text(encoding="utf-8"))
        papers_by_question = json.loads((base / "papers.json").read_text(encoding="utf-8"))
        base_store = SQLiteReportStore(str(base / "human.db"))
        base_reports = {summary.question: base_store.get(summary.id) for summary in base_store.list_reports(100000)}
        for item in questions:
            store.save(base_reports[item["question"]])
        print(f"Kept {len(questions)} targets of {base}")
    for index, row in enumerate(sample, start=len(questions) + 1):
        papers = [to_paper(document) for document in row["referenced"]]
        question = QUESTION_TEMPLATE.format(title=row["title"].strip(), abstract=abstract_text({"hierarchy": row["abstract"]}))
        field = (row["fields_of_study"] or ["general"])[0].lower()
        questions.append({"id": f"O{index:02d}", "domain": field, "topic": row["title"].strip(), "question": question, "oarw_id": str(row["id"])})
        papers_by_question[question] = [p.model_dump() for p in papers]
        markdown, references = human_markdown(row, papers)
        store.save(
            ResearchReport(
                question=question,
                papers=papers,
                synthesis=SynthesisOutput(open_gaps=[]),
                related_work_markdown=markdown,
                references=references,
            )
        )
    (out / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "papers.json").write_text(json.dumps(papers_by_question, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out / 'questions.json'}, {out / 'papers.json'}, {human_db}")


if __name__ == "__main__":
    main()
