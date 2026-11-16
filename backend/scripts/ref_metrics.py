"""ROUGE and SacreBLEU of saved reports against the human text (DEC-EVAL-16; reads saved reports, 0 LLM calls).

Reference-based secondary metrics: they measure similarity of wording to the human text, not support (evidence.md 6.3, 6.4).
Headings, the reference list and every citation mark are removed from the human text and from each arm before scoring, so
that only the prose is compared; the mean word count of each arm is reported next to the scores.

`score` needs `pip install rouge-score sacrebleu` (not in requirements; run it in a separate virtual environment) and reads
the databases with sqlite3 only. `compare` needs no extra package and prints paired Wilcoxon tests against a baseline arm.

    python scripts/ref_metrics.py score --human data/oarw/test_50/human.db --arm vera=...db --arm vera-direct=...db --out ref_metrics.json
    PYTHONPATH=. python scripts/ref_metrics.py compare --results ref_metrics.json --baseline vera
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
from pathlib import Path

CITATION = re.compile(r"\[\s*R\d+(?:\s*[,;]\s*R\d+)*\s*\]")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s.*$", re.MULTILINE)


def prepare(markdown: str) -> str:
    """The prose of a report: before the reference list, without headings and citation marks, one line of single spaces."""
    body = markdown.split("## References", 1)[0]
    body = CITATION.sub(" ", HEADING.sub(" ", body))
    return re.sub(r"\s+", " ", body).strip()


def load_texts(db_path: str) -> dict[str, str]:
    """{question: prepared prose} of every report in a SQLite report database."""
    connection = sqlite3.connect(db_path)
    try:
        rows = [json.loads(payload) for (payload,) in connection.execute("SELECT payload FROM reports")]
    finally:
        connection.close()
    return {row["question"]: prepare(row["related_work_markdown"]) for row in rows}


def score(human_db: str, arms: dict[str, str]) -> dict:
    from rouge_score import rouge_scorer
    import sacrebleu

    human = load_texts(human_db)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    result: dict = {"targets": len(human), "arms": {}}
    for name, path in arms.items():
        texts = load_texts(path)
        if set(texts) != set(human):
            raise ValueError(f"{name}: its questions differ from the human reports ({len(texts)} against {len(human)})")
        questions = sorted(human)
        per_target = []
        for question in questions:
            hypothesis, reference = texts[question], human[question]
            row = {"question": question, "words": len(hypothesis.split())}
            for key, value in scorer.score(reference, hypothesis).items():
                row[f"{key}_p"], row[f"{key}_r"], row[f"{key}_f"] = value.precision, value.recall, value.fmeasure
            row["bleu"] = sacrebleu.sentence_bleu(hypothesis, [reference]).score
            per_target.append(row)
        corpus = sacrebleu.corpus_bleu([texts[q] for q in questions], [[human[q] for q in questions]])
        mean = lambda key: statistics.fmean(row[key] for row in per_target)  # noqa: E731
        result["arms"][name] = {
            "per_target": per_target,
            "mean": {key: mean(key) for key in per_target[0] if key != "question"},
            "corpus_bleu": corpus.score,
            "human_words": statistics.fmean(len(text.split()) for text in human.values()),
        }
    return result


def compare(results: dict, baseline: str, seed: int = 1) -> list[str]:
    from scripts.blind_compare import wilcoxon_signed_rank

    base = {row["question"]: row for row in results["arms"][baseline]["per_target"]}
    lines = []
    for name, arm in results["arms"].items():
        if name == baseline:
            continue
        for key in ("rouge1_f", "rouge2_f", "rougeL_f", "bleu"):
            diffs = [row[key] - base[row["question"]][key] for row in arm["per_target"]]
            lines.append(
                f"{name} against {baseline}, {key}: mean difference {statistics.fmean(diffs):+.4f}, "
                f"higher on {sum(d > 0 for d in diffs)}, lower on {sum(d < 0 for d in diffs)}, "
                f"Wilcoxon p = {wilcoxon_signed_rank(diffs, seed=seed):.4f}"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("score")
    s.add_argument("--human", required=True)
    s.add_argument("--arm", action="append", required=True, help="name=path/to/db (repeat)")
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--results", required=True)
    c.add_argument("--baseline", required=True)
    args = parser.parse_args()
    if args.mode == "score":
        result = score(args.human, dict(spec.split("=", 1) for spec in args.arm))
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        for name, arm in result["arms"].items():
            m = arm["mean"]
            print(
                f"{name:16s} R1 {m['rouge1_f']:.3f}  R2 {m['rouge2_f']:.3f}  RL {m['rougeL_f']:.3f}  "
                f"BLEU {m['bleu']:.1f} (corpus {arm['corpus_bleu']:.1f})  words {m['words']:.0f} (human {arm['human_words']:.0f})"
            )
    else:
        print("\n".join(compare(json.loads(Path(args.results).read_text(encoding="utf-8")), args.baseline)))


if __name__ == "__main__":
    main()
