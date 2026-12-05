"""Blind hand-read comparison of two or more writer arms (DEC-EVAL-27; reads saved reports, 0 LLM calls).

`build`: every multi-cited sentence of every arm goes into ONE shuffled sheet (arm and target only in `key.csv`), plus
`--retest` repeated rows. The reader fills `label` (DEC-EVAL-24 labels: supported, over_attribution, connective_only
[forced synthesis across unrelated problems], unsupported) in one sitting.
`analyse`: supported share with exact intervals per arm and per target group, paired per-target Wilcoxon test with a
target bootstrap interval (main test), sentence-level Fisher test, fault mix, test-retest agreement and drift against an
earlier labelling of the same sentences.
`readings`: the same sentences read in several sittings (each sheet built with another seed): per-reading shares, raw
agreement, pairwise Cohen, Fleiss kappa and Gwet AC1, majority label (tie: the middle one in SEVERITY) and the arm test on it.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from scripts.handread_sheet import cited_sentences, traced_sources

LABELS = ("supported", "over_attribution", "connective_only", "unsupported")
SEVERITY = ("supported", "connective_only", "over_attribution", "unsupported")  # order used only to break a three-way tie


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% interval, by bisection (no scipy)."""
    def cdf(x: int, p: float) -> float:
        return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1))

    def solve(pred) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if pred(mid) else (lo, mid)
        return lo

    lower = solve(lambda p: 1 - cdf(k - 1, p) < 0.025) if k else 0.0
    upper = solve(lambda p: cdf(k, p) > 0.025) if k < n else 1.0
    return lower, upper


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    r1, c1, n = a + b, a + c, a + b + c + d

    def pmf(x: int) -> float:
        return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)

    p0 = pmf(a)
    return sum(pmf(x) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1) if pmf(x) <= p0 * (1 + 1e-9))


def wilcoxon_signed_rank(diffs: list[float], samples: int = 200_000, seed: int = 1) -> float:
    """Two-sided p by random sign permutations of the mid-ranks of |diff| (zeros dropped)."""
    nz = [x for x in diffs if abs(x) > 1e-12]
    if not nz:
        return 1.0
    order = sorted(range(len(nz)), key=lambda i: abs(nz[i]))
    ranks = [0.0] * len(nz)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) < 1e-9:
            j += 1
        for q in range(i, j + 1):
            ranks[order[q]] = (i + j) / 2 + 1
        i = j + 1
    total = sum(ranks)
    observed = abs(sum(r for r, x in zip(ranks, nz) if x > 0) - total / 2)
    rng = random.Random(seed)
    hits = sum(abs(sum(r for r in ranks if rng.random() < 0.5) - total / 2) >= observed - 1e-9 for _ in range(samples))
    return hits / samples


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[x] * cb[x] for x in ca) / n / n  # over the labels that occur: the check against AttributionBench is binary
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def build(arms: dict[str, str], questions_file: str, retest: int, seed: int, out_dir: str, per_arm: int | None = None, per_target: int = 2, sample_seed: int | None = None) -> dict:
    from app.store import SQLiteReportStore

    wanted = {q["question"] for q in json.load(open(questions_file, encoding="utf-8"))}
    rng = random.Random(seed if sample_seed is None else sample_seed)  # draws the sample
    items: dict[str, dict] = {}
    for arm, path in arms.items():
        store = SQLiteReportStore(path)
        for summary in sorted(store.list_reports(1000), key=lambda s: s.question):
            if summary.question not in wanted:
                continue
            report = store.get(summary.id)
            papers = {r.label: next((p for p in report.papers if p.id == r.paper_id), None) for r in report.references}
            for sentence, labels in cited_sentences(report.related_work_markdown, 2):
                key = sentence.strip()
                if not all(papers.get(l) for l in labels):
                    raise ValueError(f"cited paper missing in {arm}: {summary.question[:40]}")
                if key in items:
                    items[key]["arm"] = "both"
                    continue
                items[key] = dict(
                    arm=arm, target=summary.question[:60], sentence=sentence,
                    cited=[(l, papers[l].title, papers[l].abstract) for l in labels],
                    trace=traced_sources(report, sentence, labels),
                )
    base = list(items.values())
    if per_arm is not None:  # a seeded random sample of `per_arm` sentences of each arm, at most `per_target` from one target
        by_arm_items: dict[str, list[dict]] = defaultdict(list)
        for item in base:
            by_arm_items[item["arm"]].append(item)
        base = []
        for arm in sorted(by_arm_items):
            pool = by_arm_items[arm]
            rng.shuffle(pool)
            taken: Counter = Counter()
            chosen = 0
            for item in pool:
                if chosen >= per_arm:
                    break
                if taken[item["target"]] < per_target:
                    taken[item["target"]] += 1
                    base.append(item)
                    chosen += 1
    if sample_seed is not None:  # same sentences as the sheet of `sample_seed`, another order and other repeated rows (several readers)
        rng = random.Random(seed)
    repeats = rng.sample(base, min(retest, len(base)))
    rows = [(r, None) for r in base] + [(r, True) for r in repeats]
    rng.shuffle(rows)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    first_row: dict[int, int] = {}
    key_rows = []
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "sentence", "cited_papers", "traced_sentences", "trace_exact", "label", "trace_supported", "note"])
        for i, (r, is_repeat) in enumerate(rows, 1):
            traced = "candidates (unit ids repeat across papers)\n" + "\n".join(
                f"{l}: " + " | ".join(r["trace"][l]) for l, _, _ in r["cited"] if r["trace"].get(l)
            )
            w.writerow([i, r["sentence"], "\n\n".join(f"{l} {t} :: {a}" for l, t, a in r["cited"]), traced, "", "", "", ""])
            if not is_repeat:
                first_row[id(r)] = i
            key_rows.append([i, r["arm"], r["target"], id(r) if is_repeat else None])
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as k:
        kw = csv.writer(k)
        kw.writerow(["row", "arm", "target", "repeat_of"])
        for i, arm, target, rid in key_rows:
            kw.writerow([i, arm, target, first_row[rid] if rid is not None else ""])
    return {"distinct": len(base), "arms": dict(Counter(r["arm"] for r in base)), "repeats": len(repeats), "rows": len(rows)}


def analyse(sheet_dir: str, arm_a: str, arm_b: str, questions_file: str, earlier: str | None = None, seed: int = 1) -> dict:
    d = Path(sheet_dir)
    sheet, key = _read(d / "sheet.csv"), _read(d / "key.csv")
    labels = [r["label"].strip() for r in sheet]
    bad = [(i + 1, l) for i, l in enumerate(labels) if l not in LABELS]
    if bad:
        raise ValueError(f"rows without a valid label: {bad[:10]}")
    qs = json.load(open(questions_file, encoding="utf-8"))
    old = {q["question"][:60] for q in qs[:20]}
    by_arm: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(key):
        if not k["repeat_of"]:
            by_arm[k["arm"]].append(i)

    def share(idx: list[int]) -> dict:
        k, n = sum(labels[i] == "supported" for i in idx), len(idx)
        lo, hi = clopper_pearson(k, n)
        return {"supported": k, "n": n, "share": k / n, "ci95": (lo, hi), "labels": dict(Counter(labels[i] for i in idx))}

    result: dict = {"rows": len(sheet), "arms": {a: share(by_arm[a]) for a in (arm_a, arm_b)}, "groups": {}}
    for arm in (arm_a, arm_b):
        for name, keep in (("old", lambda t: t in old), ("new", lambda t: t not in old)):
            idx = [i for i in by_arm[arm] if keep(key[i]["target"])]
            if idx:
                result["groups"][f"{arm}/{name}"] = share(idx)
    a, b = result["arms"][arm_a], result["arms"][arm_b]
    result["fisher_p"] = fisher_two_sided(a["supported"], a["n"] - a["supported"], b["supported"], b["n"] - b["supported"])

    per_target: dict[str, dict[str, list[int]]] = defaultdict(lambda: {arm_a: [0, 0], arm_b: [0, 0]})
    for arm in (arm_a, arm_b):
        for i in by_arm[arm]:
            cell = per_target[key[i]["target"]][arm]
            cell[1] += 1
            cell[0] += labels[i] == "supported"
    diffs = [v[arm_a][0] / v[arm_a][1] - v[arm_b][0] / v[arm_b][1] for v in per_target.values() if v[arm_a][1] and v[arm_b][1]]
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(20_000))
    result["paired"] = {
        "targets": len(diffs), "mean_diff": sum(diffs) / len(diffs),
        "higher": sum(x > 0 for x in diffs), "lower": sum(x < 0 for x in diffs), "equal": sum(x == 0 for x in diffs),
        "wilcoxon_p": wilcoxon_signed_rank(diffs, seed=seed), "bootstrap95": (boot[500], boot[19_500]),
    }
    repeats = [(labels[int(k["repeat_of"]) - 1], labels[i]) for i, k in enumerate(key) if k["repeat_of"]]
    if repeats:
        result["retest"] = {"agree": sum(x == y for x, y in repeats), "n": len(repeats), "kappa": cohen_kappa(repeats)}
    if earlier:
        old_labels = {r["sentence"].strip(): r["label"].strip() for r in _read(Path(earlier))}
        pairs = [(old_labels[sheet[i]["sentence"].strip()], labels[i]) for i in by_arm[arm_a] if sheet[i]["sentence"].strip() in old_labels]
        if pairs:
            result["drift"] = {
                "n": len(pairs), "agree": sum(x == y for x, y in pairs),
                "earlier_supported": sum(x == "supported" for x, _ in pairs), "now_supported": sum(y == "supported" for _, y in pairs),
            }
    return result


def fleiss_kappa(rows: list[list[str]]) -> float:
    """Fleiss' kappa for items each rated by the same number of raters (rows[i] = the labels given to item i)."""
    n_items, m = len(rows), len(rows[0])
    counts = [Counter(r) for r in rows]
    p_i = [(sum(c[x] ** 2 for x in LABELS) - m) / (m * (m - 1)) for c in counts]
    p_j = [sum(c[x] for c in counts) / (n_items * m) for x in LABELS]
    po, pe = sum(p_i) / n_items, sum(x * x for x in p_j)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def gwet_ac1(rows: list[list[str]]) -> float:
    """Gwet's AC1 for items each rated by the same number of raters; stays stable when one label is very common."""
    n_items, m = len(rows), len(rows[0])
    counts = [Counter(r) for r in rows]
    po = sum((sum(c[x] ** 2 for x in LABELS) - m) / (m * (m - 1)) for c in counts) / n_items
    p_j = [sum(c[x] for c in counts) / (n_items * m) for x in LABELS]
    pe = sum(p * (1 - p) for p in p_j) / (len(LABELS) - 1)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def majority_label(labels: list[str]) -> str:
    """The label given by most readings; when all differ, the middle one in SEVERITY (fixed before reading)."""
    top, count = Counter(labels).most_common(1)[0]
    if count > 1 or len(labels) < 3:
        return top
    return sorted(labels, key=SEVERITY.index)[len(labels) // 2]


def _arm_test(rows: list[tuple[str, str, str]], arm_a: str, arm_b: str, seed: int = 1) -> dict:
    """Supported share per arm, sentence-level Fisher and paired per-target tests; rows = (arm, target, label)."""
    out: dict = {"arms": {}}
    for arm in (arm_a, arm_b):
        k = sum(1 for a, _, l in rows if a == arm and l == "supported")
        n = sum(1 for a, _, _ in rows if a == arm)
        out["arms"][arm] = {"supported": k, "n": n, "share": k / n, "ci95": clopper_pearson(k, n)}
    a, b = out["arms"][arm_a], out["arms"][arm_b]
    out["fisher_p"] = fisher_two_sided(a["supported"], a["n"] - a["supported"], b["supported"], b["n"] - b["supported"])
    cells: dict[str, dict[str, list[int]]] = defaultdict(lambda: {arm_a: [0, 0], arm_b: [0, 0]})
    for arm, target, label in rows:
        if arm in (arm_a, arm_b):
            cells[target][arm][1] += 1
            cells[target][arm][0] += label == "supported"
    # sorted, so the Monte-Carlo p and the bootstrap do not depend on the order of the rows
    diffs = sorted(v[arm_a][0] / v[arm_a][1] - v[arm_b][0] / v[arm_b][1] for v in cells.values() if v[arm_a][1] and v[arm_b][1])
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(20_000))
    out["paired"] = {
        "targets": len(diffs), "mean_diff": sum(diffs) / len(diffs),
        "higher": sum(x > 0 for x in diffs), "lower": sum(x < 0 for x in diffs), "equal": sum(x == 0 for x in diffs),
        "wilcoxon_p": wilcoxon_signed_rank(diffs, seed=seed), "bootstrap95": (boot[500], boot[19_500]),
    }
    gap = a["share"] - b["share"]
    if gap > 0.05 and out["fisher_p"] < 0.05 and out["paired"]["wilcoxon_p"] < 0.05:
        out["rule"] = "shown to raise"
    elif gap <= 0.05 and gap >= -0.05 or gap < 0:
        out["rule"] = "not shown"
    else:
        out["rule"] = "not decidable"
    return out


def analyse_readings(sheet_dirs: list[str], arm_a: str, arm_b: str, seed: int = 1) -> dict:
    """Several readings of the same distinct sentences (same arms in every sheet, another order and other repeated rows)."""
    readings: list[dict[str, str]] = []
    meta: dict[str, tuple[str, str]] = {}
    retest = []
    for d in sheet_dirs:
        sheet, key = _read(Path(d) / "sheet.csv"), _read(Path(d) / "key.csv")
        labels = [r["label"].strip() for r in sheet]
        bad = [(i + 1, l) for i, l in enumerate(labels) if l not in LABELS]
        if bad:
            raise ValueError(f"{d}: rows without a valid label: {bad[:10]}")
        one, these = {}, {}
        for r, k, l in zip(sheet, key, labels):
            if not k["repeat_of"]:
                one[r["sentence"].strip()] = l
                these[r["sentence"].strip()] = (k["arm"], k["target"])
        reps = [(labels[int(k["repeat_of"]) - 1], labels[i]) for i, k in enumerate(key) if k["repeat_of"]]
        retest.append({"agree": sum(x == y for x, y in reps), "n": len(reps), "kappa": cohen_kappa(reps)} if reps else None)
        if meta and these != meta:
            raise ValueError(f"{d}: the sentences or their arms differ from the first sheet")
        meta = meta or these
        readings.append(one)
    sentences = sorted(meta)
    m = len(readings)
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            p = [(readings[i][x], readings[j][x]) for x in sentences]
            pairs.append({
                "readings": (i + 1, j + 1), "agree": sum(a == b for a, b in p) / len(p), "kappa": cohen_kappa(p),
                "ac1": gwet_ac1([[a, b] for a, b in p]),
            })
    consensus = [majority_label([r[x] for r in readings]) for x in sentences]
    result: dict = {
        "readings": m, "distinct": len(sentences), "retest": retest, "pairs": pairs,
        "fleiss_kappa": fleiss_kappa([[r[x] for r in readings] for x in sentences]),
        "ac1": gwet_ac1([[r[x] for r in readings] for x in sentences]),
        "all_agree": sum(len({r[x] for r in readings}) == 1 for x in sentences) / len(sentences),
        "each": [_arm_test([(*meta[x], r[x]) for x in sentences], arm_a, arm_b, seed) for r in readings],
        "majority": _arm_test([(*meta[x], l) for x, l in zip(sentences, consensus)], arm_a, arm_b, seed),
    }
    if m == 3:
        # leave one judge out: the label of the other two, kept only where they agree (no tie rule is needed)
        loo = []
        for i in range(m):
            a_, b_ = [r for j, r in enumerate(readings) if j != i]
            kept = [x for x in sentences if a_[x] == b_[x]]
            loo.append({"left_out": i + 1, "kept": len(kept), "test": _arm_test([(*meta[x], a_[x]) for x in kept], arm_a, arm_b, seed)})
        result["leave_one_out"] = loo
    for arm in (arm_a, arm_b):
        shares = [t["arms"][arm]["share"] for t in result["each"]]
        result.setdefault("mean_share", {})[arm] = {"mean": sum(shares) / m, "min": min(shares), "max": max(shares)}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--arm", action="append", required=True, help="name=path/to/db (repeat)")
    b.add_argument("--questions-file", required=True)
    b.add_argument("--retest", type=int, default=30)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--sample-seed", type=int, default=None, help="draw the --per-arm sample with this seed and use --seed only for the order and the repeated rows (the same sentences for several readers)")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--per-arm", type=int, default=None, help="sample this many sentences per arm (default: all)")
    b.add_argument("--per-target", type=int, default=2, help="with --per-arm: at most this many sentences from one target")
    a = sub.add_parser("analyse")
    a.add_argument("--dir", required=True)
    a.add_argument("--a", required=True, help="arm name of the tested arm")
    a.add_argument("--b", required=True, help="arm name of the baseline")
    a.add_argument("--questions-file", required=True)
    a.add_argument("--earlier", help="sheet.csv of an earlier labelling of the same sentences")
    r = sub.add_parser("readings")
    r.add_argument("--dirs", nargs="+", required=True, help="sheet folders of the readings (labelled sheet.csv and key.csv)")
    r.add_argument("--a", required=True, help="arm name of the tested arm")
    r.add_argument("--b", required=True, help="arm name of the baseline")
    args = ap.parse_args()
    if args.mode == "build":
        arms = dict(spec.split("=", 1) for spec in args.arm)
        print(build(arms, args.questions_file, args.retest, args.seed, args.out_dir, args.per_arm, args.per_target, args.sample_seed))
    elif args.mode == "readings":
        print(json.dumps(analyse_readings(args.dirs, args.a, args.b), indent=2, default=list))
    else:
        print(json.dumps(analyse(args.dir, args.a, args.b, args.questions_file, args.earlier), indent=2, default=list))


if __name__ == "__main__":
    main()
