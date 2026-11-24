"""Split a blind multi-reading comparison into the development targets (O01-O20) and the new targets (O21-O50).

Reads the labelled sheets of `blind_compare.py readings` (same sentences, several readers), takes the majority label of
each sentence (as `analyse_readings` does), and reports per arm the supported share and the supported multi-cited
sentences per target on the 30 new targets and on the 20 development targets, plus the arm test on each part
(`_arm_test`). 0 LLM calls. Descriptive: the split was fixed by the target ids, not chosen after reading.

Usage: PYTHONPATH=. python scripts/dev_new_split.py --dirs data/oarw/test_50/handread_graph_r1 ... --a vera --b vera-noedges
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.blind_compare import SEVERITY, _arm_test, _read, majority_label  # noqa: F401

NEW_FROM = 21  # O21..O50 are the targets no prompt was tuned on


def is_new(questions: list[dict], prefix: str) -> bool:
    """A sheet names a target by the first 60 characters of its question; two such prefixes are shared by two targets,
    and every target that shares one lies on the same side of the split (checked here)."""
    numbers = [int(q["id"][1:]) for q in questions if q["question"].startswith(prefix)]
    if not numbers:
        raise ValueError(f"target prefix {prefix!r} matches no question")
    sides = {n >= NEW_FROM for n in numbers}
    if len(sides) != 1:
        raise ValueError(f"target prefix {prefix!r} matches targets on both sides of the split")
    return sides.pop()


def split(dirs: list[str], arm_a: str, arm_b: str, questions_file: str) -> dict:
    readings: list[dict[str, str]] = []
    meta: dict[str, tuple[str, str]] = {}
    for d in dirs:
        sheet, key = _read(Path(d) / "sheet.csv"), _read(Path(d) / "key.csv")
        one = {}
        for r, k in zip(sheet, key):
            if not k["repeat_of"]:
                one[r["sentence"].strip()] = r["label"].strip()
                meta.setdefault(r["sentence"].strip(), (k["arm"], k["target"]))
        readings.append(one)
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    n_targets = {"new": sum(int(q["id"][1:]) >= NEW_FROM for q in questions)}
    n_targets["dev"] = len(questions) - n_targets["new"]
    n_targets["all"] = len(questions)
    rows = {part: [] for part in ("new", "dev", "all")}
    for sentence, (arm, prefix) in meta.items():
        label = majority_label([r[sentence] for r in readings])
        for part in ("all", "new" if is_new(questions, prefix) else "dev"):
            rows[part].append((arm, prefix, label))
    result: dict = {}
    for part, part_rows in rows.items():
        test = _arm_test(part_rows, arm_a, arm_b)
        # per target over every target of the part, including targets with no multi-cited sentence
        per_target = {
            arm: sum(1 for a, _, l in part_rows if a == arm and l == "supported") / n_targets[part] for arm in (arm_a, arm_b)
        }
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for a, _, l in part_rows:
            if a in (arm_a, arm_b):
                counts[a][l] += 1
        result[part] = {"targets": n_targets[part], "test": test, "supported_per_target": per_target, "labels": counts}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--questions-file", default="data/oarw/test_50/questions.json")
    args = ap.parse_args()
    print(json.dumps(split(args.dirs, args.a, args.b, args.questions_file), indent=2, default=dict, ensure_ascii=False))


if __name__ == "__main__":
    main()
