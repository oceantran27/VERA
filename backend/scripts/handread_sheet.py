"""Blind hand-read sheet of cited sentences for DEC-EVAL-21 / DEC-EVAL-24 (reads saved reports, 0 LLM calls).

Draws a fixed-seed sample of cited sentences (by default every sentence with at least one citation, `--min-papers`
raises the threshold) from the saved drafts of several arms on the same targets. The sheet shows the sentence, the
abstract of every cited paper and, for arms that keep a trace (`ResearchReport.writer_trace`), the original abstract
sentences of the units the writer used; the arm is hidden and the order shuffled, the key file maps rows back to arm
and target. Labels (one per sentence): supported, over_attribution, connective_only (forced synthesis across unrelated problems), unsupported. `trace_supported`
(yes/no: are the cited papers supported by the traced sentences alone) is filled only on rows with `trace_exact = yes`:
unit ids repeat across papers, so for a sentence that cites several papers the traced sentences are candidates.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

from app.models import ResearchReport
from app.store import SQLiteReportStore

CITE = re.compile(r"\[(R\d+(?:\s*,\s*R\d+)*)\]")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


def cited_sentences(markdown: str, min_papers: int = 1) -> list[tuple[str, list[str]]]:
    body = markdown.split("## References")[0]
    out = []
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for sentence in SPLIT.split(line.strip()):
            labels = sorted({l.strip() for m in CITE.findall(sentence) for l in m.split(",")})
            if labels and len(labels) >= min_papers:
                out.append((sentence, labels))
    return out


def multi_cited_sentences(markdown: str) -> list[tuple[str, list[str]]]:
    return cited_sentences(markdown, 2)


def traced_sources(report: ResearchReport, sentence: str, labels: list[str]) -> dict[str, list[str]]:
    """Per cited label, the distinct original abstract sentences of the units the writer listed for this sentence.

    Empty when the report keeps no trace for the sentence (flat writer). Unit ids repeat across papers, so for a
    sentence that cites several papers the result can include sentences the writer meant for another paper.
    """
    entry = next((w for w in report.writer_trace if w.text.strip() == sentence.strip()), None)
    if entry is None:
        return {}
    ids = set(entry.unit_ids)
    label_to_paper = {r.label: r.paper_id for r in report.references}
    papers = {p.id: p for p in report.papers}
    result: dict[str, list[str]] = {}
    for label in labels:
        paper = papers.get(label_to_paper.get(label, ""))
        if paper is None:
            continue
        seen: list[str] = []
        for unit in report.units:
            if unit.paper_id == paper.id and unit.unit_id in ids:
                parent = paper.abstract[unit.parent_start : unit.parent_end].strip()
                if parent and parent not in seen:
                    seen.append(parent)
        result[label] = seen
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/db (repeat)")
    ap.add_argument("--per-arm", type=int, default=20)
    ap.add_argument("--min-papers", type=int, default=1, help="only sentences citing at least this many papers")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool = []
    for spec in args.arm:
        arm, path = spec.split("=", 1)
        store = SQLiteReportStore(path)
        rows = []
        for summary in sorted(store.list_reports(1000), key=lambda s: s.question):
            report = store.get(summary.id)
            papers = {r.label: next((p for p in report.papers if p.id == r.paper_id), None) for r in report.references}
            for sentence, labels in cited_sentences(report.related_work_markdown, args.min_papers):
                if all(papers.get(l) for l in labels):
                    trace = traced_sources(report, sentence, labels)
                    rows.append((arm, summary.question[:60], sentence, [(l, papers[l].title, papers[l].abstract) for l in labels], trace))
        rng.shuffle(rows)
        print(f"{arm}: {len(rows)} cited sentences (>= {args.min_papers} papers), taking {min(args.per_arm, len(rows))}")
        pool.extend(rows[: args.per_arm])
    rng.shuffle(pool)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f, open(out / "key.csv", "w", newline="", encoding="utf-8") as k:
        w, kw = csv.writer(f), csv.writer(k)
        w.writerow(["row", "sentence", "cited_papers", "traced_sentences", "trace_exact", "label", "trace_supported", "note"])
        kw.writerow(["row", "arm", "target"])
        for i, (arm, target, sentence, cited, trace) in enumerate(pool, start=1):
            exact = "yes" if trace and len(cited) == 1 else ""
            heading = "" if not trace else ("" if exact else "candidates (unit ids repeat across papers)\n")
            traced = heading + "\n".join(f"{l}: " + " | ".join(trace[l]) for l, _, _ in cited if trace.get(l))
            w.writerow([i, sentence, "\n\n".join(f"{l} {t} :: {a}" for l, t, a in cited), traced, exact, "", "", ""])
            kw.writerow([i, arm, target])
    print(f"wrote {len(pool)} rows to {out}")


if __name__ == "__main__":
    main()
