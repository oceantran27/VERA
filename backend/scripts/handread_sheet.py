"""Blind hand-read sheet of multi-cited sentences for DEC-EVAL-21 / DEC-EVAL-24 (reads saved reports, 0 LLM calls).

Draws a fixed-seed sample of sentences that cite >= 2 papers from the saved drafts of several arms on the same
targets. The sheet shows the sentence and the abstract of every cited paper, with the arm hidden and the order
shuffled; the key file maps rows back to arm and target. Labels (one per sentence): supported, over_attribution,
connective_only, unsupported.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

from app.store import SQLiteReportStore

CITE = re.compile(r"\[(R\d+(?:\s*,\s*R\d+)*)\]")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


def multi_cited_sentences(markdown: str) -> list[tuple[str, list[str]]]:
    body = markdown.split("## References")[0]
    out = []
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for sentence in SPLIT.split(line.strip()):
            labels = sorted({l.strip() for m in CITE.findall(sentence) for l in m.split(",")})
            if len(labels) >= 2:
                out.append((sentence, labels))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/db (repeat)")
    ap.add_argument("--per-arm", type=int, default=20)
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
            for sentence, labels in multi_cited_sentences(report.related_work_markdown):
                if all(papers.get(l) for l in labels):
                    rows.append((arm, summary.question[:60], sentence, [(l, papers[l].title, papers[l].abstract) for l in labels]))
        rng.shuffle(rows)
        print(f"{arm}: {len(rows)} multi-cited sentences, taking {min(args.per_arm, len(rows))}")
        pool.extend(rows[: args.per_arm])
    rng.shuffle(pool)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f, open(out / "key.csv", "w", newline="", encoding="utf-8") as k:
        w, kw = csv.writer(f), csv.writer(k)
        w.writerow(["row", "sentence", "cited_papers", "label", "note"])
        kw.writerow(["row", "arm", "target"])
        for i, (arm, target, sentence, cited) in enumerate(pool, start=1):
            w.writerow([i, sentence, "\n\n".join(f"{l} {t} :: {a}" for l, t, a in cited), "", ""])
            kw.writerow([i, arm, target])
    print(f"wrote {len(pool)} rows to {out}")


if __name__ == "__main__":
    main()
