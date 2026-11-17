"""Query relevance of saved reports (reads saved reports, 0 LLM calls).

How close to the user's query is what a report writes, compared with what it could have written? All similarities are
cosines of the local embedding model (`LOCAL_EMBEDDING_MODEL`, the one that groups the papers), so the numbers are free and
repeatable. They are a similarity of wording and topic, not a judgement of support.

Per report (one question) it measures:
- `written`: mean cosine between the query and each sentence of the written prose (headings, references and citation
  marks removed, as in `ref_metrics.prepare`); the same for every arm and for the human text.
- `pool`: mean cosine between the query and every abstract sentence of the report's papers (what could be written).
- `lift` = written - pool: positive when the text is closer to the query than its source material.
- `cited_paper` / `uncited_paper`: mean cosine between the query and title + abstract of the papers the text cites / never cites.
- `used_unit` / `unused_unit` and `top1_used` against `top1_chance` (arms with a `writer_trace` only): among the units of
  the papers the text cites, the mean cosine of the units the writer listed against the others; for each cited paper with
  at least 2 sentences, whether the most query-similar sentence is one the writer used, against the chance of that (the mean
  of 1 / sentences of the paper, a used sentence being counted once per paper). A unit id repeats across papers, so a unit
  is "used" by a cited paper when its id is listed in a sentence that cites that paper.

    PYTHONPATH=. python scripts/query_relevance.py --human data/oarw/test/human.db --arm vera=data/oarw/test/vera-v7-r1.db --out q.json
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
from pathlib import Path

import numpy as np

from scripts.ref_metrics import CITATION, prepare

TITLE = re.compile(r'titled\s+"(.+?)"', re.DOTALL)


def load_reports(db_path: str) -> tuple[dict[str, dict], int]:
    """({question: latest report payload}, number of reports beyond one per question)."""
    connection = sqlite3.connect(db_path)
    try:
        rows = [json.loads(payload) for (payload,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()
    latest: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r.get("created_at", "")):
        latest[row["question"]] = row
    return latest, len(rows) - len(latest)


def query_text(question: str, mode: str) -> str:
    if mode == "title":
        match = TITLE.search(question)
        return match.group(1).strip() if match else question
    return question


def written_sentences(markdown: str) -> list[str]:
    from app.utils.sentence_splitter import split_abstract_into_sentences

    return [sentence.text for sentence in split_abstract_into_sentences(prepare(markdown))]


def cited_labels(markdown: str) -> set[str]:
    return {label for mark in CITATION.findall(markdown) for label in re.findall(r"R\d+", mark)}


def used_units_by_paper(report: dict) -> dict[str, set[str]]:
    """{paper id: unit ids the writer listed in a sentence that cites the paper}."""
    paper_of_label = {ref["label"]: ref["paper_id"] for ref in report.get("references", [])}
    used: dict[str, set[str]] = {}
    for sentence in report.get("writer_trace", []):
        for label in cited_labels(sentence["text"]):
            if label in paper_of_label:
                used.setdefault(paper_of_label[label], set()).update(sentence.get("unit_ids", []))
    return used


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def measure(report: dict, mode: str, encode) -> dict:
    """The measures of one report. `encode(texts)` returns unit-length vectors, one row per text."""
    from app.utils.sentence_splitter import split_abstract_into_sentences

    query = query_text(report["question"], mode)
    papers = {paper["id"]: paper for paper in report["papers"]}
    pool_texts = {pid: [s.text for s in split_abstract_into_sentences(paper["abstract"] or "")] for pid, paper in papers.items()}
    written = written_sentences(report["related_work_markdown"])
    paper_texts = [f'{paper["title"]}. {paper["abstract"] or ""}'.strip() for paper in papers.values()]
    flat_pool = [text for texts in pool_texts.values() for text in texts]
    vectors = encode([query] + written + flat_pool + paper_texts)
    similarity = vectors[1:] @ vectors[0]
    written_sim = similarity[: len(written)]
    pool_sim_all = similarity[len(written) : len(written) + len(flat_pool)]
    paper_sim = dict(zip(papers, similarity[len(written) + len(flat_pool) :]))
    pool_sim: dict[str, list[float]] = {}
    offset = 0
    for pid, texts in pool_texts.items():
        pool_sim[pid] = [float(x) for x in pool_sim_all[offset : offset + len(texts)]]
        offset += len(texts)

    label_of = {ref["paper_id"]: ref["label"] for ref in report.get("references", [])}
    cited = cited_labels(report["related_work_markdown"])
    cited_ids = [pid for pid in papers if label_of.get(pid) in cited]
    uncited_ids = [pid for pid in papers if pid not in cited_ids]
    result: dict = {
        "question": report["question"],
        "sentences": len(written),
        "papers": len(papers),
        "uncited_papers": len(uncited_ids),
        "written": float(written_sim.mean()) if len(written) else None,
        "pool": float(pool_sim_all.mean()) if len(flat_pool) else None,
        "cited_paper": _mean([float(paper_sim[p]) for p in cited_ids]),
        "uncited_paper": _mean([float(paper_sim[p]) for p in uncited_ids]),
    }
    result["lift"] = None if result["written"] is None or result["pool"] is None else result["written"] - result["pool"]

    used = used_units_by_paper(report)
    if used:
        unit_sim: dict[tuple[str, str], float] = {}
        units = [u for u in report.get("units", []) if u["paper_id"] in cited_ids]
        if units:
            unit_vec = encode([u["text"] for u in units])
            for unit, vector in zip(units, unit_vec):
                unit_sim[(unit["paper_id"], unit["unit_id"])] = float(vector @ vectors[0])
        used_sims, unused_sims, top1, chance = [], [], [], []
        for pid in cited_ids:
            keys = [key for key in unit_sim if key[0] == pid]
            chosen = [key for key in keys if key[1] in used.get(pid, set())]
            used_sims += [unit_sim[k] for k in chosen]
            unused_sims += [unit_sim[k] for k in keys if k not in chosen]
            if len(keys) >= 2 and chosen:
                best = max(keys, key=lambda k: unit_sim[k])
                top1.append(float(best in chosen))
                chance.append(min(1.0, len(chosen) / len(keys)))
        result.update(
            used_unit=_mean(used_sims),
            unused_unit=_mean(unused_sims),
            top1_used=_mean(top1),
            top1_chance=_mean(chance),
            top1_papers=len(top1),
        )
    return result


def summarize(rows: list[dict]) -> dict:
    keys = ("sentences", "uncited_papers", "written", "pool", "lift", "cited_paper", "uncited_paper", "used_unit", "unused_unit", "top1_used", "top1_chance")
    summary: dict = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        summary[key] = statistics.fmean(values) if values else None
    lifts = [row["lift"] for row in rows if row.get("lift") is not None]
    summary["lift_positive"], summary["lift_negative"] = sum(x > 0 for x in lifts), sum(x < 0 for x in lifts)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--human", help="human report database (written text only)")
    parser.add_argument("--arm", action="append", default=[], help="name=path/to/db (repeat)")
    parser.add_argument("--query", choices=["question", "title"], default="question")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from app.config import get_settings
    from app.embeddings import load_local_embedding_model

    model = load_local_embedding_model(get_settings().local_embedding_model)
    encode = lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=float)  # noqa: E731

    sources = ([("human", args.human)] if args.human else []) + [tuple(spec.split("=", 1)) for spec in args.arm]
    result: dict = {"query": args.query, "arms": {}}
    for name, path in sources:
        reports, duplicates = load_reports(path)
        rows = [measure(report, args.query, encode) for report in reports.values()]
        result["arms"][name] = {"targets": len(rows), "extra_reports_ignored": duplicates, "mean": summarize(rows), "per_target": rows}
        m = result["arms"][name]["mean"]
        fmt = lambda v: "  -  " if v is None else f"{v:.3f}"  # noqa: E731
        print(
            f"{name:16s} targets {len(rows)} (+{duplicates} extra)  written {fmt(m['written'])}  pool {fmt(m['pool'])}  "
            f"lift {fmt(m['lift'])} (+{m['lift_positive']}/-{m['lift_negative']})  cited paper {fmt(m['cited_paper'])} / uncited {fmt(m['uncited_paper'])} "
            f"({m['uncited_papers']:.1f} uncited)  used unit {fmt(m['used_unit'])} / unused {fmt(m['unused_unit'])}  top1 {fmt(m['top1_used'])} vs chance {fmt(m['top1_chance'])}"
        )
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
