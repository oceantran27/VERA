"""Blind hand-read sheet of single-cited sentences of one arm (reads saved reports, 0 LLM calls).

A seeded random sample of sentences that cite exactly one paper, at most `--per-target` from one target, from the saved
reports of one arm. Same labels as `handread_sheet.py` (`supported`, `over_attribution`, `connective_only`,
`unsupported`); the traced original abstract sentences are exact for a single-cited sentence, so `trace_supported`
(yes/no: do the traced sentences alone support the sentence) is filled on every row. Writes `sheet.csv`, `key.csv`
and a reading copy `sheet.md` into `--out-dir`.

Usage: PYTHONPATH=. python scripts/single_cited_sample.py --db data/oarw/test_50/vera-q-r1.db --arm vera --questions-file data/oarw/test_50/questions.json --out-dir data/oarw/test_50/handread_single
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from app.store import SQLiteReportStore
from scripts.handread_sheet import cited_sentences, traced_sources


def sample(db: str, arm: str, questions_file: str, n: int, seed: int, per_target: int, out_dir: str) -> dict:
    ids = {q["question"]: q["id"] for q in json.loads(Path(questions_file).read_text(encoding="utf-8"))}
    store = SQLiteReportStore(db)
    pool = []
    for summary in sorted(store.list_reports(1000), key=lambda s: ids.get(s.question, "")):
        if summary.question not in ids:
            continue
        report = store.get(summary.id)
        papers = {r.label: next(p for p in report.papers if p.id == r.paper_id) for r in report.references}
        for sentence, labels in cited_sentences(report.related_work_markdown, 1):
            if len(labels) == 1:
                paper = papers[labels[0]]
                traced = traced_sources(report, sentence, labels).get(labels[0], [])
                pool.append(dict(target=ids[summary.question], sentence=sentence, label=labels[0], title=paper.title,
                                 abstract=paper.abstract, traced=traced))
    rng = random.Random(seed)
    rng.shuffle(pool)
    taken: Counter = Counter()
    rows = []
    for item in pool:
        if len(rows) >= n:
            break
        if taken[item["target"]] < per_target:
            taken[item["target"]] += 1
            rows.append(item)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f, open(out / "key.csv", "w", newline="", encoding="utf-8") as k:
        w, kw = csv.writer(f), csv.writer(k)
        w.writerow(["row", "sentence", "cited_paper", "traced_sentences", "trace_exact", "label", "trace_supported", "note"])
        kw.writerow(["row", "arm", "target"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["sentence"], f"{r['label']} {r['title']} :: {r['abstract']}", " | ".join(r["traced"]), "yes", "", "", ""])
            kw.writerow([i, arm, r["target"]])
    with open(out / "sheet.md", "w", encoding="utf-8") as m:
        m.write("# Single-cited sentences: blind reading copy\n\nLabels: supported / over_attribution / connective_only / unsupported. "
                "Fill the label (and trace_supported yes/no) in `sheet.csv`, row by row.\n\n")
        for i, r in enumerate(rows, 1):
            m.write(f"## Row {i}\n\n**Sentence:** {r['sentence']}\n\n**Traced original sentence(s):** {' | '.join(r['traced']) or '(none)'}\n\n"
                    f"**Cited paper {r['label']}:** {r['title']}\n\n{r['abstract']}\n\n")
    return {"pool": len(pool), "targets_in_pool": len({p["target"] for p in pool}), "rows": len(rows), "targets_in_sample": len(taken)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--questions-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--per-target", type=int, default=1)
    a = ap.parse_args()
    print(json.dumps(sample(a.db, a.arm, a.questions_file, a.n, a.seed, a.per_target, a.out_dir)))


if __name__ == "__main__":
    main()
